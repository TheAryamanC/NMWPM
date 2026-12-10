import numpy as np
import scipy.sparse
import torch
import torch.nn as nn

from .circuits import DetectorGraph, check_integer

# the code below is duplicated from ideal/model.py

# input checks
def check_tensor(name, value, number_of_dimensions):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor")
    if value.dim() != number_of_dimensions:
        raise ValueError(f"{name} must have {number_of_dimensions} dimensions, but it has {value.dim()}")

# we need some way of figuring out the position of each stabilizer
# from the original Attention Is All You Need paper - sinusoidal encoding
def generate_positional_encoding(positions, embedding_dimension):
    check_tensor("positions", positions, 1)
    if not positions.is_floating_point():
        raise TypeError("positions must be a tensor of floats")
    check_integer("embedding_dimension", embedding_dimension, 2)
    if embedding_dimension % 2 != 0:
        raise ValueError("embedding_dimension must be even, since half is sine and half is cosine")
    half_dimension = embedding_dimension // 2 # half to sine, half to cosine
    frequencies = 10000.0 ** (-torch.arange(half_dimension, dtype=torch.float32) * 2 / embedding_dimension)
    scaled_positions = positions[:, None] * frequencies[None, :]
    return torch.cat([torch.sin(scaled_positions), torch.cos(scaled_positions)], dim=1)

# mlp used for feature transformations
def mlp(input_dimension, hidden_dimension, output_dimension):
    check_integer("input_dimension", input_dimension, 1)
    check_integer("hidden_dimension", hidden_dimension, 1)
    check_integer("output_dimension", output_dimension, 1)
    return nn.Sequential(
        nn.Linear(input_dimension, hidden_dimension),
        nn.ReLU(),
        nn.Linear(hidden_dimension, output_dimension)
    )

# this will be the graph layer which gives attention to neighboring nodes (stabilizers here, detectors in the circuit-level network)
class GraphAttentionLayer(nn.Module):
    def __init__(self, hidden_dimension, number_of_heads):
        super().__init__()
        check_integer("hidden_dimension", hidden_dimension, 1)
        check_integer("number_of_heads", number_of_heads, 1)
        self.hidden_dimension = hidden_dimension

        # normalizes the vectors before attention
        self.attention_norm = nn.LayerNorm(hidden_dimension)

        # each head has its own query, key and value matrices (one hidden_dimension x hidden_dimension matrix per head)
        # query = "what am I looking for", key = "what do I have", value = "what I pass on to my neighbors"
        self.query_weight = nn.Parameter(torch.empty(number_of_heads, hidden_dimension, hidden_dimension))
        self.query_bias = nn.Parameter(torch.zeros(number_of_heads, hidden_dimension))
        self.key_weight = nn.Parameter(torch.empty(number_of_heads, hidden_dimension, hidden_dimension))
        self.key_bias = nn.Parameter(torch.zeros(number_of_heads, hidden_dimension))
        self.value_weight = nn.Parameter(torch.empty(number_of_heads, hidden_dimension, hidden_dimension))
        self.value_bias = nn.Parameter(torch.zeros(number_of_heads, hidden_dimension))
        for weight in (self.query_weight, self.key_weight, self.value_weight):
            nn.init.xavier_uniform_(weight) # standard random starting values for attention weights

        # the gate decides how much of its own vector each stabilizer keeps vs how much of its neighbors' message it takes
        self.self_layer = nn.Linear(hidden_dimension, hidden_dimension)
        self.gate_layer = nn.Linear(3 * hidden_dimension, 1, bias=False)

        # normalizes the vectors before the mlp, which works out what the gathered information means
        # it expands to 4 times the size, as is standard in transformers, and uses GELU (a smoother version of ReLU)
        self.mlp_norm = nn.LayerNorm(hidden_dimension)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dimension, 4 * hidden_dimension),
            nn.GELU(),
            nn.Linear(4 * hidden_dimension, hidden_dimension)
        )

    # each stabilizer gathers information from its neighbors and mixes it with its own vector
    def attention(self, stabilizer_vectors, adjacency_matrix):
        # stabilizer_vectors has shape (runs, stabilizers, hidden_dimension)
        # the queries, keys and values have shape (runs, heads, stabilizers, hidden_dimension)
        # the einsum multiplies every stabilizer's vector by every head's matrix
        # letters: r = run, s = stabilizer, h = head, i = input number, o = output number
        queries = torch.einsum("rsi,hio->rhso", stabilizer_vectors, self.query_weight) + self.query_bias[None, :, None, :]
        keys = torch.einsum("rsi,hio->rhso", stabilizer_vectors, self.key_weight) + self.key_bias[None, :, None, :]
        values = torch.einsum("rsi,hio->rhso", stabilizer_vectors, self.value_weight) + self.value_bias[None, :, None, :]

        # a score for every pair of stabilizers: how much stabilizer A should listen to stabilizer B
        # dividing by the square root of the vector size keeps the scores from getting too large
        scores = (queries @ keys.transpose(-1, -2)) / self.hidden_dimension ** 0.5

        # stabilizers that are not neighbors get a score of -infinity, which becomes 0 after softmax
        scores = scores.masked_fill(~adjacency_matrix[None, None], float("-inf"))

        # softmax turns each stabilizer's scores into weights that add up to 1
        attention_weights = scores.softmax(dim=-1)

        # each stabilizer's message is the weighted average of its neighbors' values, then averaged over the heads
        neighbor_messages = (attention_weights @ values).mean(dim=1)

        # the gate is one number between 0 and 1 for each stabilizer, based on its own vector and the message
        own_vectors = self.self_layer(stabilizer_vectors)
        gate = torch.sigmoid(self.gate_layer(torch.cat([neighbor_messages, own_vectors, neighbor_messages - own_vectors], dim=-1)))
        return gate * own_vectors + (1 - gate) * neighbor_messages

    # this takes in a vector corresponding to each stabilizer and returns the updated vector
    def forward(self, stabilizer_vectors, adjacency_matrix):
        check_tensor("stabilizer_vectors", stabilizer_vectors, 3)
        if stabilizer_vectors.shape[-1] != self.hidden_dimension:
            raise ValueError(f"each stabilizer vector must have size {self.hidden_dimension}, but it has size {stabilizer_vectors.shape[-1]}")
        check_tensor("adjacency_matrix", adjacency_matrix, 2)
        if adjacency_matrix.dtype != torch.bool:
            raise TypeError("adjacency_matrix must be a tensor of booleans")
        number_of_nodes = stabilizer_vectors.shape[1]
        if adjacency_matrix.shape != (number_of_nodes, number_of_nodes):
            raise ValueError(f"adjacency_matrix must have shape ({number_of_nodes}, {number_of_nodes}), but it has shape {tuple(adjacency_matrix.shape)}")

        # attention, then add the input back so no information is lost
        stabilizer_vectors = self.attention(self.attention_norm(stabilizer_vectors), adjacency_matrix) + stabilizer_vectors

        # mlp, then add the input back again
        stabilizer_vectors = self.feed_forward(self.mlp_norm(stabilizer_vectors)) + stabilizer_vectors
        return stabilizer_vectors

# the code below is new for the circuit-level network

# the error -> detector matrix (1 if the error fires the detector) has 0s almost everywhere, so it is kept sparse (only the 1s are stored)
# this divides each row by its number of 1s, so multiplying by it gives the average over the 1s of that row (a row of all 0s stays all 0s)
def averaging_matrix(matrix):
    if not scipy.sparse.issparse(matrix):
        raise TypeError("matrix must be a scipy sparse matrix")
    matrix = scipy.sparse.csr_matrix(matrix, dtype=np.float64)
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    one_over_row_sums = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    matrix = (scipy.sparse.diags(one_over_row_sums) @ matrix).tocoo()
    indices = torch.tensor(np.vstack([matrix.row, matrix.col]), dtype=torch.long)
    values = torch.tensor(matrix.data, dtype=torch.float32)
    # the indices come from scipy, so they are already valid - this skips torch's slow checks (and the warning it gives otherwise)
    with torch.sparse.check_sparse_tensor_invariants(enable=False):
        return torch.sparse_coo_tensor(indices, values, matrix.shape).coalesce()

# multiplies a sparse (rows, columns) matrix with the vectors of every run, which have shape (runs, columns, hidden_dimension)
def apply_sparse_matrix(matrix, vectors):
    if not isinstance(matrix, torch.Tensor) or not matrix.is_sparse or matrix.dim() != 2:
        raise TypeError("matrix must be a 2-dimensional torch sparse tensor")
    check_tensor("vectors", vectors, 3)
    number_of_runs, number_of_columns, hidden_dimension = vectors.shape
    if number_of_columns != matrix.shape[1]:
        raise ValueError(f"vectors must have {matrix.shape[1]} rows per run, but it has {number_of_columns}")
    side_by_side = vectors.permute(1, 0, 2).reshape(number_of_columns, number_of_runs * hidden_dimension)
    result = torch.sparse.mm(matrix, side_by_side)
    return result.reshape(matrix.shape[0], number_of_runs, hidden_dimension).permute(1, 0, 2)

# this is the layer which lets errors share information with each other, through the detectors they fire
# it replaces the transformer layers of the ideal model - attention at that scale is computationally impractical
# instead, each detector gathers the average of the errors that fire it, and each error gathers the average of its detectors' messages back
# so two errors that fire the same detector hear about each other - if one of them already explains a detection event, the other becomes less likely
class ErrorMessageLayer(nn.Module):
    def __init__(self, hidden_dimension):
        super().__init__()
        check_integer("hidden_dimension", hidden_dimension, 1)
        self.hidden_dimension = hidden_dimension

        # normalizes the vectors before passing messages
        self.error_norm = nn.LayerNorm(hidden_dimension)

        # what each error keeps from its own vector
        self.self_layer = nn.Linear(hidden_dimension, hidden_dimension)

        # what each detector passes back to its errors (no bias, since it is added to self_layer, which already has one)
        self.detector_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)

        # turns the combined vector back into an update of the error vector
        self.output_layer = nn.Linear(hidden_dimension, hidden_dimension)

    # this takes in a vector for each error and returns the updated vector
    def forward(self, error_vectors, errors_to_detectors, detectors_to_errors):
        check_tensor("error_vectors", error_vectors, 3)
        if error_vectors.shape[-1] != self.hidden_dimension:
            raise ValueError(f"each error vector must have size {self.hidden_dimension}, but it has size {error_vectors.shape[-1]}")

        normalized_vectors = self.error_norm(error_vectors)

        # error -> detector -> error: each detector averages the errors that fire it, then each error averages its detectors' messages
        detector_messages = apply_sparse_matrix(errors_to_detectors, normalized_vectors)
        messages_back = apply_sparse_matrix(detectors_to_errors, self.detector_layer(detector_messages))

        # combine with the error's own vector, GELU (like the feed forward part of the graph layers), then add the input back so no information is lost
        return self.output_layer(nn.functional.gelu(self.self_layer(normalized_vectors) + messages_back)) + error_vectors

# this is the full network
# it takes in the detection events and the probability of every error
# it returns 1 logit for each error
class ErrorProbabilityPredictor(nn.Module):
    def __init__(self, detector_graph, hidden_dimension, number_of_heads, number_of_detector_layers, number_of_error_layers):
        super().__init__()
        if not isinstance(detector_graph, DetectorGraph):
            raise TypeError("detector_graph must be a DetectorGraph")
        check_integer("hidden_dimension", hidden_dimension, 4)
        if hidden_dimension % 4 != 0:
            raise ValueError("hidden_dimension must be divisible by 4, since the type and positional encoding pieces each get a quarter of it")
        check_integer("number_of_heads", number_of_heads, 1)
        check_integer("number_of_detector_layers", number_of_detector_layers, 0)
        check_integer("number_of_error_layers", number_of_error_layers, 0)

        # 1. detection events -> initial detector vectors
        # each detector vector is built from 3 pieces: type, positional encoding and a learned ID
        # the first 2 pieces each get a quarter of the vector, and the learned ID gets the full vector
        # unlike the ideal model, there are no separate coordinates or position pieces - the positional encoding of (x, y, t) already says where and when the detector is
        quarter_dimension = hidden_dimension // 4
        positional_encoding_dimension = 8 # 8 numbers each for x, y and t, so 24 in total

        # first, we get the facts about each detector from the detector graph - these are the same in every run
        coordinates = torch.tensor(detector_graph.detector_coordinates, dtype=torch.float32)
        types = nn.functional.one_hot(torch.tensor(detector_graph.detector_types), 2).float() # X-type = [1, 0], Z-type = [0, 1]
        positional_encodings = torch.cat([generate_positional_encoding(coordinates[:, coordinate], positional_encoding_dimension) for coordinate in range(3)], dim=1)

        # we store these facts in the model
        self.register_buffer("detector_types", types, persistent=False)
        self.register_buffer("detector_positional_encodings", positional_encodings, persistent=False)

        # now the parts that are learned during training
        self.type_layer = nn.Linear(2, quarter_dimension)
        self.positional_encoding_mlp = mlp(3 * positional_encoding_dimension, quarter_dimension, quarter_dimension)

        # a learned ID for each detector
        self.detector_ids = nn.Embedding(detector_graph.number_of_detectors, hidden_dimension)

        # all 3 pieces are combined into one vector, which is then normalized to keep the numbers stable during training
        self.combine_layer = nn.Linear(2 * quarter_dimension + hidden_dimension, hidden_dimension)
        self.combine_norm = nn.LayerNorm(hidden_dimension)

        # 2. graph layers over the detectors
        # which detectors are neighbors: some error fires both of them
        self.register_buffer("adjacency_matrix", torch.tensor(detector_graph.adjacency_matrix), persistent=False)
        self.detector_layers = nn.ModuleList(GraphAttentionLayer(hidden_dimension, number_of_heads) for _ in range(number_of_detector_layers))

        # 3. detector vectors -> initial error vectors
        # each error vector is built from 3 pieces: the average of the X-type detectors it fires, the average of the Z-type detectors it fires, and its fixed features + its probability
        error_detector_matrix = detector_graph.error_detector_matrix
        for name, detector_type in (("x_detector_averages", 0), ("z_detector_averages", 1)):
            only_this_type = scipy.sparse.diags((detector_graph.detector_types == detector_type).astype(np.float64))
            self.register_buffer(name, averaging_matrix(error_detector_matrix @ only_this_type), persistent=False)
        self.register_buffer("error_features", torch.tensor(detector_graph.error_features), persistent=False)

        # the 3 pieces each go through their own linear layer and are added together
        self.x_detector_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.z_detector_layer = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.error_feature_layer = nn.Linear(detector_graph.error_features.shape[1] + 1, hidden_dimension) # the fixed features + the probability
        self.error_vector_layer = nn.Linear(hidden_dimension, hidden_dimension)
        self.error_vector_norm = nn.LayerNorm(hidden_dimension)

        # 4. message-passing layers over the errors
        self.register_buffer("errors_to_detectors", averaging_matrix(error_detector_matrix.T), persistent=False)
        self.register_buffer("detectors_to_errors", averaging_matrix(error_detector_matrix), persistent=False)
        self.error_layers = nn.ModuleList(ErrorMessageLayer(hidden_dimension) for _ in range(number_of_error_layers))

        # 5. error vectors -> 1 logit per error
        self.error_layer = nn.Linear(hidden_dimension, 1)
        nn.init.zeros_(self.error_layer.weight)
        nn.init.zeros_(self.error_layer.bias)

    def forward(self, detection_events, error_probabilities):
        check_tensor("detection_events", detection_events, 2)
        number_of_detectors = self.detector_ids.num_embeddings
        if detection_events.shape[1] != number_of_detectors:
            raise ValueError(f"detection_events must have {number_of_detectors} columns (one per detector), but it has {detection_events.shape[1]}")
        if ((detection_events != 0) & (detection_events != 1)).any():
            raise ValueError("detection_events must only contain 0 and 1")
        check_tensor("error_probabilities", error_probabilities, 1)
        if error_probabilities.dtype != torch.float64:
            raise TypeError("error_probabilities must be a tensor of 64-bit floats")
        number_of_errors = self.error_features.shape[0]
        if error_probabilities.shape[0] != number_of_errors:
            raise ValueError(f"error_probabilities must have {number_of_errors} values (one per error), but it has {error_probabilities.shape[0]}")
        if not ((error_probabilities > 0) & (error_probabilities < 1)).all():
            raise ValueError("error_probabilities must all be more than 0 and less than 1")

        # 1. detection events -> initial detector vectors
        number_of_runs = detection_events.shape[0]
        fired = detection_events.float().unsqueeze(-1) # add a last dimension of size 1, so it can multiply each detector's vector

        types = self.type_layer(self.detector_types)
        positional_encodings = self.positional_encoding_mlp(self.detector_positional_encodings)
        ids = self.detector_ids.weight
        detector_vectors = torch.cat([types, positional_encodings, ids], dim=-1).expand(number_of_runs, -1, -1)

        # flip the sign of the vectors of detectors that did not fire
        detector_vectors = (2 * fired - 1) * detector_vectors

        # combine the pieces into one vector of size hidden_dimension, then normalize it
        detector_vectors = self.combine_norm(self.combine_layer(detector_vectors))

        # 2. graph layers over the detectors
        # each layer lets every detector gather information from its neighbors, so after 4 layers it knows about detectors further away
        for layer in self.detector_layers:
            detector_vectors = layer(detector_vectors, self.adjacency_matrix)

        # 3. detector vectors -> initial error vectors
        probability_log_odds = torch.log(error_probabilities / (1 - error_probabilities)).float()
        features = torch.cat([self.error_features, probability_log_odds.unsqueeze(-1)], dim=-1)
        feature_vectors = self.error_feature_layer(features.expand(number_of_runs, -1, -1).contiguous())
        x_detector_vectors = apply_sparse_matrix(self.x_detector_averages, self.x_detector_layer(detector_vectors))
        z_detector_vectors = apply_sparse_matrix(self.z_detector_averages, self.z_detector_layer(detector_vectors))
        error_vectors = x_detector_vectors + z_detector_vectors + feature_vectors
        error_vectors = self.error_vector_norm(self.error_vector_layer(nn.functional.relu(error_vectors)))

        # 4. message-passing layers over the errors
        # each layer lets every error hear from the errors that share a detector with it, so after 2 layers it also hears from errors one step further away
        for layer in self.error_layers:
            error_vectors = layer(error_vectors, self.errors_to_detectors, self.detectors_to_errors)

        # 5. error vectors -> 1 logit per error (the probability's log-odds + the learned correction)
        return probability_log_odds + self.error_layer(error_vectors).squeeze(-1)

# builds the network from the configuration saved in a checkpoint
def build_model(detector_graph, configuration):
    if not isinstance(detector_graph, DetectorGraph):
        raise TypeError("detector_graph must be a DetectorGraph")
    if not isinstance(configuration, dict):
        raise TypeError("configuration must be a dictionary")
    missing_keys = [key for key in ("basis", "distance", "hidden_dimension", "number_of_heads", "number_of_detector_layers", "number_of_error_layers") if key not in configuration]
    if missing_keys:
        raise ValueError(f"configuration is missing {', '.join(missing_keys)}")

    # a model only works on the circuit it was trained on: it has one learned ID per detector and one output per error
    for key in ("basis", "distance"):
        if configuration[key] != getattr(detector_graph, key):
            raise ValueError(f"the model was trained with {key} {configuration[key]!r}, but the detector graph has {key} {getattr(detector_graph, key)!r}")

    return ErrorProbabilityPredictor(
        detector_graph,
        hidden_dimension=configuration["hidden_dimension"],
        number_of_heads=configuration["number_of_heads"],
        number_of_detector_layers=configuration["number_of_detector_layers"],
        number_of_error_layers=configuration["number_of_error_layers"]
    )
