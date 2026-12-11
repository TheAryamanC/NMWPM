# Now that we have the models, we need to take the output (the probability of each error) and hand it to a decoder that actually performs MWPM to do the error correction
# This is the circuit-level version of ideal/decode.py:
#   the network gives the probability that each error in the detector error model happened (instead of I/X/Z/Y per qubit)
#   these are turned into the probability of each matching edge, then into weights, and MWPM is run twice (the second time with correlated weights)

import numpy as np
import pymatching
import scipy.sparse
import torch

from .circuits import DetectorGraph, build_detector_error_model, check_integer
from .model import ErrorProbabilityPredictor, build_model

# (modifiable) the runs are decoded this many at a time, so memory does not run out
RUNS_PER_NETWORK_CALL = 64

# we need a way of getting those probabilities in the first place
class Decoder:
    def __init__(self, detector_graph, model, device=None, runs_per_network_call=RUNS_PER_NETWORK_CALL):
        if not isinstance(detector_graph, DetectorGraph):
            raise TypeError("detector_graph must be a DetectorGraph")
        if not isinstance(model, ErrorProbabilityPredictor):
            raise TypeError("model must be an ErrorProbabilityPredictor")
        if model.detector_ids.num_embeddings != detector_graph.number_of_detectors or model.error_features.shape[0] != detector_graph.number_of_errors:
            raise ValueError("model was built for a different circuit (the numbers of detectors or errors do not match)")
        check_integer("runs_per_network_call", runs_per_network_call, 1)

        self.detector_graph = detector_graph
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.runs_per_network_call = runs_per_network_call

        # the network is only used to make predictions here, so it is put in evaluation mode
        self.model = model.to(self.device).eval()

        # the pairs of edges that are parts of the same error, needed by correlated_correction - they only depend on the circuit, so they are found once
        self.edge_pairs = build_edge_pairs(detector_graph)

    # load a model saved by train.py (or one of the files in release/): Decoder.load_from_model("model.pt")
    # the file holds the weights ("model") and the settings it was trained with ("configuration"), which say which circuit and network to rebuild
    @classmethod
    def load_from_model(cls, path, device=None, runs_per_network_call=RUNS_PER_NETWORK_CALL):
        device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(path, map_location=device, weights_only=True)
        if "model" not in saved or "configuration" not in saved:
            raise ValueError(f"{path} is not a model saved by train.py (it has no model weights or no configuration)")
        configuration = saved["configuration"]

        # rebuild the same detector graph and network, then put the trained weights in (the same as train.py builds them)
        detector_error_model = build_detector_error_model(configuration["basis"], configuration["distance"], configuration["maximum_probability_error"])
        detector_graph = DetectorGraph(detector_error_model, configuration["basis"], configuration["distance"])
        model = build_model(detector_graph, configuration)
        model.load_state_dict(saved["model"])

        # keep the settings too, so the code that loaded the model can see what it was trained on (e.g. its range of error probabilities)
        decoder = cls(detector_graph, model, device, runs_per_network_call)
        decoder.configuration = configuration
        return decoder

    # detection_events: one row per run, one column per detector (1 = fired)
    # error_probabilities: the detector error model's probability of each error (from detector_graph.probability_of_each_error)
    # returns the probability that each error happened, according to the network
    def logits_to_error_probabilities(self, detection_events, error_probabilities):
        detection_events = np.asarray(detection_events)
        if detection_events.ndim != 2 or detection_events.shape[1] != self.detector_graph.number_of_detectors:
            raise ValueError(f"detection_events must have one row per run and {self.detector_graph.number_of_detectors} columns, but it has shape {detection_events.shape}")
        # the rest (only 0 and 1, the probabilities) is checked by the model
        network_input = torch.as_tensor(detection_events, dtype=torch.float32, device=self.device)
        error_probabilities = torch.as_tensor(error_probabilities, dtype=torch.float64, device=self.device)

        # run the network, then turn each score into a probability
        with torch.no_grad():
            error_scores = self.model(network_input, error_probabilities)
        return torch.sigmoid(error_scores.double()).cpu().numpy()

    # detection_events: one row per run, one column per detector (1 = fired), from the circuit at this error_probability
    # returns one number per run: 1 = the decoder thinks the logical observable was flipped, 0 = not
    def decode_detection_events(self, detection_events, error_probability):
        detection_events = np.asarray(detection_events)
        if detection_events.ndim != 2 or detection_events.shape[1] != self.detector_graph.number_of_detectors:
            raise ValueError(f"detection_events must have one row per run and {self.detector_graph.number_of_detectors} columns, but it has shape {detection_events.shape}")
        if not np.isin(detection_events, (0, 1)).all():
            raise ValueError("detection_events must only contain 0 and 1")
        detection_events = detection_events.astype(np.uint8)

        # the detector error model's probability of each error at this error probability - an input of the network (error_probability is checked here)
        error_model_probabilities = self.detector_graph.probability_of_each_error(error_probability)

        # unlike the ideal decoder, runs where no detector fired still go through the network and MWPM
        logical_flips = np.zeros(detection_events.shape[0], dtype=np.uint8)
        # runs_per_network_call runs at a time: network, then edge probabilities, then matching
        for start in range(0, detection_events.shape[0], self.runs_per_network_call):
            chunk = detection_events[start:start + self.runs_per_network_call]

            # 1. the network's probability of each error, then the probability of each edge
            error_probabilities = self.logits_to_error_probabilities(chunk, error_model_probabilities)
            edge_probabilities = probability_of_each_edge(self.detector_graph, error_probabilities)

            # 2. the correlated correction of each run, and whether it flips the logical observable
            for run in range(chunk.shape[0]):
                logical_flips[start + run] = correlated_correction(self.detector_graph, self.edge_pairs, chunk[run], error_probabilities[run], edge_probabilities[run])
        return logical_flips

# probabilities are kept at least this far from 0 and 1, so the weight never needs log(0)
SMALLEST_PROBABILITY = 1e-7

# the code below is duplicated from ideal/decode.py
# now with these probabilities, we need to create the weights for MWPM
# the weight is log((1 - p) / p): likely errors get a small (or negative) weight, unlikely errors get a large weight
# MWPM picks the correction with the smallest total weight, which is then the most likely correction
def error_probability_to_graph_weight(error_probabilities):
    error_probabilities = np.asarray(error_probabilities, dtype=np.float64)
    if np.isnan(error_probabilities).any() or (error_probabilities < 0).any() or (error_probabilities > 1).any():
        raise ValueError("error_probabilities must be between 0 and 1")

    # keep the probabilities away from exactly 0 and 1, where the weight would be infinite
    error_probabilities = np.clip(error_probabilities, SMALLEST_PROBABILITY, 1.0 - SMALLEST_PROBABILITY)

    # p < 0.5 gives a positive weight, p = 0.5 gives 0, and p > 0.5 gives a negative weight (MWPM then prefers to include that edge)
    return np.log((1.0 - error_probabilities) / error_probabilities)

# the code below is new for the circuit-level decoder

# an edge (or a pair of edges) is flipped when an ODD number of the errors that contain it happen, since two flips cancel out
# for independent errors with probabilities q, that probability is (1 - product of (1 - 2q)) / 2
def odd_number_terms(error_probabilities):
    error_probabilities = np.clip(np.asarray(error_probabilities, dtype=np.float64), SMALLEST_PROBABILITY, 1.0 - SMALLEST_PROBABILITY)
    # q = 0.5 would give log(0), so it is kept just above 0
    return np.log(np.maximum(np.abs(1.0 - 2.0 * error_probabilities), 1e-300)), (error_probabilities > 0.5).astype(np.float64)

# turns the added-up terms back into the probability of an odd number: (1 - sign * exp(sum of logs)) / 2
def odd_number_probability(sum_of_logs, number_of_negative_terms):
    sign = 1.0 - 2.0 * np.mod(np.rint(number_of_negative_terms), 2.0)
    return (1.0 - sign * np.exp(sum_of_logs)) / 2.0

# the probability of each matching edge, from the probability of each error
def probability_of_each_edge(detector_graph, error_probabilities):
    if not isinstance(detector_graph, DetectorGraph):
        raise TypeError("detector_graph must be a DetectorGraph")
    error_probabilities = np.atleast_2d(np.asarray(error_probabilities, dtype=np.float64))
    if error_probabilities.ndim != 2 or error_probabilities.shape[1] != detector_graph.number_of_errors:
        raise ValueError(f"error_probabilities must have one row per run and {detector_graph.number_of_errors} columns, but it has shape {error_probabilities.shape}")

    # add up the terms of all the errors each edge is part of
    logs, negatives = odd_number_terms(error_probabilities)
    edge_error_matrix = detector_graph.error_edge_matrix.T.tocsr()
    return odd_number_probability((edge_error_matrix @ logs.T).T, (edge_error_matrix @ negatives.T).T)

# the pairs of edges that are parts of the same error
def build_edge_pairs(detector_graph):
    if not isinstance(detector_graph, DetectorGraph):
        raise TypeError("detector_graph must be a DetectorGraph")
    pair_index = {} # (first edge, second edge) -> its row
    pair_rows, error_columns = [], []
    for error, edges in enumerate(detector_graph.error_edges):
        for first_edge in edges:
            for second_edge in edges:
                if first_edge != second_edge:
                    pair_rows.append(pair_index.setdefault((first_edge, second_edge), len(pair_index)))
                    error_columns.append(error)
    pairs = np.array(list(pair_index), dtype=np.int64).reshape(-1, 2)
    pair_error_matrix = scipy.sparse.csr_matrix((np.ones(len(pair_rows)), (pair_rows, error_columns)), shape=(len(pairs), detector_graph.number_of_errors))
    return pairs[:, 0], pairs[:, 1], pair_error_matrix

# runs MWPM on the detector graph
#   detection_events: one run (one bit per detector)
#   weights: one weight per edge (from error_probability_to_graph_weight) - negative weights are allowed
# returns which edges the correction uses: one number per edge, 1 = used, 0 = not
def minimum_weight_correction(detector_graph, detection_events, weights):
    if not isinstance(detector_graph, DetectorGraph):
        raise TypeError("detector_graph must be a DetectorGraph")
    detection_events = np.asarray(detection_events)
    if detection_events.shape != (detector_graph.number_of_detectors,):
        raise ValueError(f"detection_events must have one bit for each of the {detector_graph.number_of_detectors} detectors, but it has shape {detection_events.shape}")
    if not np.isin(detection_events, (0, 1)).all():
        raise ValueError("detection_events must only contain 0 and 1")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (detector_graph.number_of_edges,):
        raise ValueError(f"weights must have one weight for each of the {detector_graph.number_of_edges} edges, but it has shape {weights.shape}")

    # if nothing fired and every weight is positive, using no edges is the best correction (it has weight 0, and anything else costs more)
    if not detection_events.any() and (weights > 0).all():
        return np.zeros(detector_graph.number_of_edges, dtype=np.uint8)

    # the graph is the check matrix (detectors x edges) with these weights
    # with the identity faults matrix, edge e reports edge e, so PyMatching returns which edges it used (no two edges connect the same detectors, so each is reported on its own)
    faults = scipy.sparse.identity(detector_graph.number_of_edges, dtype=np.uint8, format="csc")
    matching = pymatching.Matching.from_check_matrix(detector_graph.check_matrix, weights=weights, faults_matrix=faults)
    return np.asarray(matching.decode(detection_events.astype(np.uint8)), dtype=np.uint8)

# correlated matching: the same rule as PyMatching's enable_correlations, but with the network's probabilities instead of the detector error model's
#   1. run MWPM once with the edge probabilities
#   2. for every pair of edges (a, b) that are parts of the same error, with a used by the first correction:
#      the probability of b given a is P(a and b) / P(a), where P(a and b) is the probability of an odd number of the errors that contain both
#      b's weight is lowered to the weight of that probability, if that is smaller (at most 0.5, so the weight never becomes negative this way)
#   3. run MWPM again with these weights - this is the correction
# returns 1 if the correction flips the logical observable, 0 if not
def correlated_correction(detector_graph, edge_pairs, detection_events, error_probabilities, edge_probabilities):
    first_edges, second_edges, pair_error_matrix = edge_pairs
    error_probabilities = np.asarray(error_probabilities, dtype=np.float64)
    if error_probabilities.shape != (detector_graph.number_of_errors,):
        raise ValueError(f"error_probabilities must have one value for each of the {detector_graph.number_of_errors} errors, but it has shape {error_probabilities.shape}")
    edge_probabilities = np.asarray(edge_probabilities, dtype=np.float64)
    if edge_probabilities.shape != (detector_graph.number_of_edges,):
        raise ValueError(f"edge_probabilities must have one value for each of the {detector_graph.number_of_edges} edges, but it has shape {edge_probabilities.shape}")
    
    # 1. the first correction
    weights = error_probability_to_graph_weight(edge_probabilities)
    used_edges = minimum_weight_correction(detector_graph, detection_events, weights)

    # if the first correction uses no edges, no weights change, so the second correction would use none either: nothing is flipped
    if not used_edges.any():
        return 0

    # 2. lower the weights of the partners of the used edges
    pairs_with_used_first_edge = used_edges[first_edges].astype(bool)
    if pairs_with_used_first_edge.any():
        logs, negatives = odd_number_terms(error_probabilities)
        errors_of_these_pairs = pair_error_matrix[pairs_with_used_first_edge]
        probability_of_both = odd_number_probability(errors_of_these_pairs @ logs, errors_of_these_pairs @ negatives)
        probability_of_first = np.maximum(edge_probabilities[first_edges[pairs_with_used_first_edge]], SMALLEST_PROBABILITY)
        conditional_probabilities = np.clip(probability_of_both / probability_of_first, SMALLEST_PROBABILITY, 0.5)
        weights = weights.copy()
        np.minimum.at(weights, second_edges[pairs_with_used_first_edge], error_probability_to_graph_weight(conditional_probabilities))

    # 3. the second correction, and whether its edges flip the logical observable (an odd number of logical-flipping edges flips it)
    used_edges = minimum_weight_correction(detector_graph, detection_events, weights)
    return int(used_edges.astype(np.int64) @ detector_graph.edge_flips_logical.astype(np.int64) % 2)
