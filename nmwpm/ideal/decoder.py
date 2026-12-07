# Now that we have the models, we need to take the output (probabilities) and hand then to a decoder that actually performs MWPM to do the error correction

import numpy as np
import pymatching
import scipy.sparse
import torch

from .codes import CSSCode, RotatedSurfaceCode, ToricCode
from .model import QubitErrorPredictor, build_model

# we need a way of getting those probabilities in the first place
class Decoder:
    # code: the ToricCode or RotatedSurfaceCode the network was trained on
    # model: the trained QubitErrorPredictor
    # device: where the network runs ("cpu" or "cuda") - by default the GPU if there is one
    def __init__(self, code, model, device=None):
        if not isinstance(code, CSSCode):
            raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
        if not isinstance(model, QubitErrorPredictor):
            raise TypeError("model must be a QubitErrorPredictor")
        if model.qubit_ids.num_embeddings != code.number_of_qubits or model.stabilizer_ids.num_embeddings != code.number_of_nodes:
            raise ValueError("model was built for a different code (the numbers of qubits or stabilizers do not match)")

        self.code = code
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        # the network is only used to make predictions here, so it is put in evaluation mode
        # this switches off dropout, which randomly zeroes numbers during training and would make the predictions random
        self.model = model.to(self.device).eval()

    # load a model saved by train.py (or one of the files in release/): Decoder.load_from_model("model.pt")
    # the file holds the weights ("model") and the settings it was trained with ("configuration"), which say which code and network to rebuild
    @classmethod
    def load_from_model(cls, path, device=None):
        device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        saved = torch.load(path, map_location=device, weights_only=True)
        if "model" not in saved or "configuration" not in saved:
            raise ValueError(f"{path} is not a model saved by train.py (it has no model weights or no configuration)")
        configuration = saved["configuration"]

        # rebuild the same code and network, then put the trained weights in
        code = ToricCode(configuration["lattice_size"]) if configuration["code"] == "toric" else RotatedSurfaceCode(configuration["lattice_size"])
        model = build_model(code, configuration)
        model.load_state_dict(saved["model"])

        # keep the settings too, so the code that loaded the model can see what it was trained on (e.g. its noise model)
        decoder = cls(code, model, device)
        decoder.configuration = configuration
        return decoder

    # syndromes: one row per run, one column per stabilizer (1 = fired)
    # returns the probabilities of I, X, Z and Y (in the order of model.ERROR_TYPES) for each qubit - shape (runs, qubits, 4)
    def logits_to_error_probabilities(self, syndromes):
        syndromes = np.asarray(syndromes)
        if syndromes.ndim != 2 or syndromes.shape[1] != self.code.number_of_stabilizers:
            raise ValueError(f"syndromes must have one row per run and {self.code.number_of_stabilizers} columns, but it has shape {syndromes.shape}")
        if not np.isin(syndromes, (0, 1)).all():
            raise ValueError("syndromes must only contain 0 and 1")

        # 1. add the boundary column (always 1) for the rotated surface code
        network_input = np.ones((syndromes.shape[0], self.code.number_of_nodes), dtype=np.int64)
        network_input[:, :self.code.number_of_stabilizers] = syndromes
        network_input = torch.as_tensor(network_input, device=self.device)

        # 2. run the network, then turn its 4 scores per qubit into probabilities (softmax)
        # no_grad: we are only making predictions, so PyTorch does not need to keep track of gradients (faster, less memory)
        with torch.no_grad():
            error_scores = self.model(network_input)
        error_probabilities = torch.softmax(error_scores, dim=-1)

        # back to a numpy array on the CPU, since PyMatching works with numpy
        return error_probabilities.cpu().numpy()

    # syndromes: one row per run, one column per stabilizer (1 = fired)
    # returns one row per run, in the same layout as code.error_parities (1 = the decoder thinks that logical operator was flipped)
    def decode_syndromes(self, syndromes):
        syndromes = np.asarray(syndromes)
        if syndromes.ndim != 2 or syndromes.shape[1] != self.code.number_of_stabilizers:
            raise ValueError(f"syndromes must have one row per run and {self.code.number_of_stabilizers} columns, but it has shape {syndromes.shape}")

        # runs where no stabilizer fired need no correction, so their answer is "nothing flipped" (all 0)
        # only the other runs are sent through the network and MWPM
        logical_flips = np.zeros((syndromes.shape[0], 2 * self.code.number_of_logical_errors), dtype=np.uint8)
        runs_with_fired_stabilizers = np.flatnonzero(syndromes.any(axis=1))
        if len(runs_with_fired_stabilizers) == 0:
            return logical_flips
        error_probabilities = self.logits_to_error_probabilities(syndromes[runs_with_fired_stabilizers])

        for run, probabilities in zip(runs_with_fired_stabilizers, error_probabilities):
            # 1. find the correlated correction
            x_correction, z_correction = correlated_correction(self.code, syndromes[run], probabilities)

            # 2. find which logical operators the correction flips
            logical_flips[run] = self.code.error_parities(x_correction[None], z_correction[None])[0]
        return logical_flips

# probabilities are kept at least this far from 0 and 1, so the weight never needs log(0)
SMALLEST_PROBABILITY = 1e-7

# now with these probabilities, we need to create the weights for MWPM
# the weight is log((1 - p) / p): likely errors get a small (or negative) weight, unlikely errors get a large weight
# MWPM picks the correction with the smallest total weight, which is then the most likely correction
def error_probability_to_graph_weight(error_probabilities):
    error_probabilities = np.asarray(error_probabilities, dtype=np.float64)
    if np.isnan(error_probabilities).any() or (error_probabilities < 0).any() or (error_probabilities > 1).any():
        raise ValueError("error_probabilities must be between 0 and 1")

    # keep the probabilities away from exactly 0 and 1, where the weight would be infinite
    error_probabilities = np.clip(error_probabilities, SMALLEST_PROBABILITY, 1.0 - SMALLEST_PROBABILITY)

    # p < 0.5 gives a positive weight, p = 0.5 gives 0, and p > 0.5 gives a negative weight (MWPM then prefers to include that qubit)
    return np.log((1.0 - error_probabilities) / error_probabilities)

# the graph MWPM runs on, for one type of stabilizer (0 = X-type, which detects Z errors; 1 = Z-type, which detects X errors)
#   each stabilizer of that type is a node
#   each qubit is an edge, between the stabilizers of that type that watch it (or between one stabilizer and the boundary, if only one watches it)
# PyMatching reads this graph straight from the rows of the stabilizer matrix for that type
def build_mwpm_graph(code, stabilizer_type):
    if not isinstance(code, CSSCode):
        raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
    if stabilizer_type not in (0, 1) or isinstance(stabilizer_type, bool):
        raise ValueError("stabilizer_type must be 0 (X-type) or 1 (Z-type)")

    # which stabilizers are of this type - used later to pick their bits out of the full syndrome
    stabilizers = np.flatnonzero(code.stabilizer_type == stabilizer_type)

    # one row per stabilizer of this type, one column per qubit (1 = the stabilizer watches the qubit)
    # PyMatching wants it as a sparse matrix (only the 1s are stored)
    graph = scipy.sparse.csc_matrix(code.stabilizer_matrix[stabilizers])

    # the faults matrix tells PyMatching what to report for each edge it uses
    # with the identity matrix, edge (qubit) q reports qubit q, so PyMatching returns which qubits to flip
    faults = scipy.sparse.identity(code.number_of_qubits, dtype=np.uint8, format="csc")

    return stabilizers, graph, faults

# runs MWPM on the graph of one type of stabilizer
#   syndrome: the full syndrome of one run (one bit per stabilizer, both types)
#   weights: one weight per qubit (from error_probability_to_graph_weight) - negative weights are allowed
# returns the correction: one number per qubit, 1 = flip it, 0 = leave it alone
def minimum_weight_correction(code, syndrome, stabilizer_type, weights):
    stabilizers, graph, faults = build_mwpm_graph(code, stabilizer_type)

    syndrome = np.asarray(syndrome)
    if syndrome.shape != (code.number_of_stabilizers,):
        raise ValueError(f"syndrome must have one bit for each of the {code.number_of_stabilizers} stabilizers, but it has shape {syndrome.shape}")
    if not np.isin(syndrome, (0, 1)).all():
        raise ValueError("syndrome must only contain 0 and 1")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (code.number_of_qubits,):
        raise ValueError(f"weights must have one weight for each of the {code.number_of_qubits} qubits, but it has shape {weights.shape}")

    # only the bits of the stabilizers of this type
    syndrome = syndrome.astype(np.uint8)[stabilizers]

    # if nothing fired and every weight is positive, flipping nothing is the best correction (it has weight 0, and anything else costs more)
    if not syndrome.any() and (weights > 0).all():
        return np.zeros(code.number_of_qubits, dtype=np.uint8)

    # build the graph with these weights and let PyMatching find the correction with the smallest total weight
    # on the rotated surface code, a stabilizer on the edge that watches 2 qubits gives 2 edges to the boundary
    # PyMatching keeps only the lighter of the two - both flip the same logical operators, so the result is the same either way
    matching = pymatching.Matching.from_check_matrix(graph, weights=weights, faults_matrix=faults)
    correction = np.zeros(code.number_of_qubits, dtype=np.uint8)
    flipped_qubits = matching.decode(syndrome)
    correction[:len(flipped_qubits)] = flipped_qubits
    return correction

# correlated matching: finds the X and Z corrections together, using the network's Y probabilities - this is what modern quantum computing system actually do
#   syndrome: the full syndrome of one run
#   error_probabilities: one row per qubit with the probabilities of I, X, Z and Y (from logits_to_error_probabilities)
# returns the X correction and the Z correction (one number per qubit each, 1 = flip)
def correlated_correction(code, syndrome, error_probabilities):
    error_probabilities = np.asarray(error_probabilities, dtype=np.float64)
    if error_probabilities.shape != (code.number_of_qubits, 4):
        raise ValueError(f"error_probabilities must have one row of 4 probabilities for each of the {code.number_of_qubits} qubits, but it has shape {error_probabilities.shape}")
    probability_i, probability_x, probability_z, probability_y = error_probabilities.T

    # numerator / denominator, but 0 where the denominator is 0 (instead of dividing by 0)
    def safe_divide(numerator, denominator):
        return np.where(denominator > 0, numerator / np.where(denominator > 0, denominator, 1.0), 0.0)

    # X first
    # Z-type stabilizers (type 1) see the X part of an error, which is there for both X and Y errors
    x_correction = minimum_weight_correction(code, syndrome, 1, error_probability_to_graph_weight(probability_x + probability_y))
    # now the Z part, using what we just decided
    #   a qubit in the X correction has an X or a Y error, so the chance it also has a Z part (a Y) is P(Y) / (P(X) + P(Y))
    #   any other qubit has no error or a Z error, so the chance of a Z part is P(Z) / (P(I) + P(Z))
    z_probabilities = np.where(x_correction == 1, safe_divide(probability_y, probability_x + probability_y), safe_divide(probability_z, probability_i + probability_z))
    z_correction_after_x = minimum_weight_correction(code, syndrome, 0, error_probability_to_graph_weight(z_probabilities))

    # Z first: the same the other way around
    # X-type stabilizers (type 0) see the Z part of an error, which is there for both Z and Y errors
    z_correction = minimum_weight_correction(code, syndrome, 0, error_probability_to_graph_weight(probability_z + probability_y))
    x_probabilities = np.where(z_correction == 1, safe_divide(probability_y, probability_z + probability_y), safe_divide(probability_x, probability_i + probability_x))
    x_correction_after_z = minimum_weight_correction(code, syndrome, 1, error_probability_to_graph_weight(x_probabilities))

    # how likely the network thinks a pair of corrections is: the sum of log P(error type) over the qubits
    # each qubit's error type is found the same way as in train.py: I = 0, X = 1, Z = 2, Y = 3
    log_probabilities = np.log(np.maximum(error_probabilities, SMALLEST_PROBABILITY))
    qubits = np.arange(code.number_of_qubits)
    def log_likelihood(x_part, z_part):
        return float(log_probabilities[qubits, x_part.astype(np.int64) + 2 * z_part.astype(np.int64)].sum())

    x_first_likelihood = log_likelihood(x_correction, z_correction_after_x)
    z_first_likelihood = log_likelihood(x_correction_after_z, z_correction)

    # keep the more likely pair; if they are equal (allowing for rounding), keep X first
    if z_first_likelihood > x_first_likelihood + 1e-9 * max(1.0, abs(x_first_likelihood)):
        return x_correction_after_z, z_correction
    return x_correction, z_correction_after_x
