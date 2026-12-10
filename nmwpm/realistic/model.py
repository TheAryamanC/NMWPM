import torch
import torch.nn as nn

from .circuits import check_integer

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

# this is the full network
# it takes in the detection events and the probability of every error
# it returns 1 logit for each error
class ErrorProbabilityPredictor(nn.Module):
    def __init__(self, detector_graph, hidden_dimension, number_of_heads, number_of_detector_layers, number_of_error_layers):
        super().__init__()
        # 1. detection events -> initial detector vectors (type, positional encoding of (x, y, t), learned ID)
        # 2. graph layers over the detectors
        # 3. detector vectors -> initial error vectors (average of its X-type and Z-type detectors, fixed error features, probability)
        # 4. message-passing layers over the errors
        # 5. error vectors -> 1 logit per error
        pass

    def forward(self, detection_events, error_probabilities):
        # 1. detection events -> initial detector vectors
        # 2. graph layers over the detectors
        # 3. detector vectors -> initial error vectors
        # 4. message-passing layers over the errors
        # 5. error vectors -> 1 logit per error (the probability's log-odds + the learned correction)
        pass

# builds the network from the configuration saved in a checkpoint
def build_model(detector_graph, configuration):
    pass
