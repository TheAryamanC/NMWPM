# Now that we have the models, we need to take the output (probabilities) and hand then to a decoder that actually performs MWPM to do the error correction

import numpy as np
import scipy.sparse
import torch

from .codes import CSSCode
from .model import QubitErrorPredictor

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

    def decode_syndromes(self):
        # 1. for each run, find the correlated correction
        # 2. find which logical operators the correction flips
        pass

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
