import torch
import torch.nn as nn

from .codes import CSSCode, check_integer

# input checks
def check_tensor(name, value, number_of_dimensions):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch tensor")
    if value.dim() != number_of_dimensions:
        raise ValueError(f"{name} must have {number_of_dimensions} dimensions, but it has {value.dim()}")

# This is the "neural" part of NMWPM
# The original paper authors used neural networks to predict the probability that each pair of fired stabilizers should be matched, which gives the edge weights
# My contribution is to instead directly predict the probability of a type of error (none, x, y, z) and then use these to set the edge weights of the graph for MWPM to find out where the errors came from

# First we need to explicitly define the predictions
ERROR_TYPES = ("I", "X", "Z", "Y") # I(dentity) is no error, Y is X and Z together

# Ok, now we are going to follow a very similar architecture to the original paper's authors'
# In the original paper (at a very high/basic level)
    # the input is the syndrome (a bit string)
    # then each stabilizer (fired or not) is turned into a vector
    # and they share information with each other (4 graph layers)
    # then the vectors of each pair of fired stabilizers are combined, and all of the pairs share information with each other (2 transformer layers)
    # then a probability per stabilizer pair is extracted and the weight is calculated and handed off to standard MWPM
# My design
    # the input is the syndrome
    # then each stabilizer (fired or not) is turned into a vector and they share information with each other using 4 graph layers
    # for each qubit, the vectors of its X stabilizers and its Z stabilizers are averaged separately, then all of the qubits share information with each other using 2 transformer layers
    # then 4 scores (logits) are calculated for each qubit, one for each type of error
    # the decoder then turns these into probabilities, calculates the weights from them and hands them off to standard MWPM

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

# this is the full network, which takes in the syndrome, runs the graph and transformer layers, and ends up with 4 logits for each qubit
# the original authors used 4 graph layers + 2 transformer layers
class QubitErrorPredictor(nn.Module):
    def __init__(self, code, hidden_dimension, number_of_heads, number_of_stabilizer_layers, number_of_qubit_layers):
        super().__init__()
        if not isinstance(code, CSSCode):
            raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
        check_integer("hidden_dimension", hidden_dimension, 4)
        if hidden_dimension % 4 != 0:
            raise ValueError("hidden_dimension must be divisible by 4, since the stabilizer vector is split into quarters")
        check_integer("number_of_heads", number_of_heads, 1)
        check_integer("number_of_stabilizer_layers", number_of_stabilizer_layers, 0)
        check_integer("number_of_qubit_layers", number_of_qubit_layers, 0)
        if number_of_qubit_layers > 0 and hidden_dimension % number_of_heads != 0:
            raise ValueError("hidden_dimension must be divisible by number_of_heads, since PyTorch's transformer layer splits the vector between the heads")

        # 1. syndrome -> initial stabilizer vectors
        # each stabilizer vector is built from 5 pieces: coordinates, type, position, positional encoding and a learned ID
        # the first 4 pieces each get a quarter of the vector, and the learned ID gets the full vector
        quarter_dimension = hidden_dimension // 4
        positional_encoding_dimension = 16 # 8 numbers for the row, 8 for the column

        # first, we get the facts about each stabilizer from the code - these are the same in every run
        coordinates = torch.tensor(code.stabilizer_coordinates, dtype=torch.float32)
        types = nn.functional.one_hot(torch.tensor(code.stabilizer_type), 2).float() # X-type = [1, 0], Z-type = [0, 1]
        positions = torch.tensor(code.position, dtype=torch.float32)
        row_encodings = generate_positional_encoding(coordinates[:, 0], positional_encoding_dimension // 2)
        column_encodings = generate_positional_encoding(coordinates[:, 1], positional_encoding_dimension // 2)
        positional_encodings = torch.cat([row_encodings, column_encodings], dim=1)

        # the rotated surface code has an extra "imaginary" boundary stabilizer, so it needs these facts too
        # it has no coordinates, type or position (all 0), and its positional encoding is the one for coordinate -1
        if code.has_boundary:
            coordinates = torch.cat([coordinates, torch.zeros(1, 2)])
            types = torch.cat([types, torch.zeros(1, 2)])
            positions = torch.cat([positions, torch.zeros(1, positions.shape[1])])
            boundary_encoding = generate_positional_encoding(torch.tensor([-1.0]), positional_encoding_dimension // 2)
            positional_encodings = torch.cat([positional_encodings, torch.cat([boundary_encoding, boundary_encoding], dim=1)])

        # we store these facts in the model so they are saved with it, but training never changes them
        self.register_buffer("stabilizer_coordinates", coordinates)
        self.register_buffer("stabilizer_types", types)
        self.register_buffer("stabilizer_positions", positions)
        self.register_buffer("stabilizer_positional_encodings", positional_encodings)

        # now the parts that are learned during training
        # keep them in this order - the order they are created in decides their starting random weights
        # each fact is turned into a quarter-size vector (the mlp hidden size is also a quarter - the original paper uses hidden_dimension)
        self.coordinates_mlp = mlp(2, quarter_dimension, quarter_dimension)
        self.position_mlp = mlp(positions.shape[1], quarter_dimension, quarter_dimension)
        self.positional_encoding_mlp = mlp(positional_encoding_dimension, quarter_dimension, quarter_dimension)
        self.type_layer = nn.Linear(2, quarter_dimension) # there are only 2 types, so one linear layer is enough

        # a learned ID for each stabilizer (including the boundary one)
        self.stabilizer_ids = nn.Embedding(code.number_of_nodes, hidden_dimension)

        # all 5 pieces are combined into one vector, which is then normalized to keep the numbers stable during training
        self.combine_layer = nn.Linear(4 * quarter_dimension + hidden_dimension, hidden_dimension)
        self.combine_norm = nn.LayerNorm(hidden_dimension)

        # 2. graph layers
        # which stabilizers are neighbors: they share a qubit, or one of them is the boundary and the other is next to it
        self.register_buffer("adjacency_matrix", torch.tensor(code.adjacency_matrix))
        self.stabilizer_layers = nn.ModuleList(GraphAttentionLayer(hidden_dimension, number_of_heads) for _ in range(number_of_stabilizer_layers))

        # 3. average into qubit vectors
        # for each qubit, we need to know which X-type and which Z-type stabilizers watch it
        # every qubit is watched by 1 or 2 stabilizers of each type (only 1 on the edge of the rotated surface code)
        # stabilizer_index[type, qubit] holds those stabilizers in 2 slots, and stabilizer_mask marks which slots are used (an unused slot holds 0)
        stabilizer_index = torch.zeros(2, code.number_of_qubits, 2, dtype=torch.long)
        stabilizer_mask = torch.zeros(2, code.number_of_qubits, 2, dtype=torch.bool)
        for stabilizer_type in (0, 1):
            for qubit in range(code.number_of_qubits):
                stabilizers = code.qubit_to_stabilizer[stabilizer_type][qubit]
                if not 1 <= len(stabilizers) <= 2:
                    raise ValueError(f"qubit {qubit} is watched by {len(stabilizers)} stabilizers of type {stabilizer_type}, but this model needs 1 or 2")
                stabilizer_index[stabilizer_type, qubit, :len(stabilizers)] = torch.tensor(stabilizers)
                stabilizer_mask[stabilizer_type, qubit, :len(stabilizers)] = True

        # these come straight from the code, so they are not saved with the model (persistent=False)
        self.register_buffer("qubit_stabilizer_index", stabilizer_index, persistent=False)
        self.register_buffer("qubit_stabilizer_mask", stabilizer_mask, persistent=False)

        # a learned ID for each qubit
        self.qubit_ids = nn.Embedding(code.number_of_qubits, hidden_dimension)

        # the 2 averages, the 2 counts and the ID are combined into one vector by an mlp, which is then normalized
        self.qubit_mlp = mlp(3 * hidden_dimension + 2, hidden_dimension, hidden_dimension)
        self.qubit_norm = nn.LayerNorm(hidden_dimension)

        # 4. transformer layers
        # every qubit looks at every other qubit (not just its neighbors), so qubits that compete to explain the same fired stabilizers can adjust each other
        # we use PyTorch's standard transformer layer: attention, add the input back, LayerNorm, then an mlp (same size as hidden_dimension), add the input back, LayerNorm
        # it also has dropout (randomly zeroing 10% of the numbers during training), which is switched off when the model is put in evaluation mode with model.eval()
        # with 0 layers, this step is skipped
        if number_of_qubit_layers == 0:
            self.qubit_transformer = None
        else:
            transformer_layer = nn.TransformerEncoderLayer(hidden_dimension, number_of_heads, dim_feedforward=hidden_dimension, batch_first=True)
            self.qubit_transformer = nn.TransformerEncoder(transformer_layer, number_of_qubit_layers, enable_nested_tensor=False) # makes number_of_qubit_layers copies of the layer

        # 5. error logits for each qubit
        # one linear layer turns each qubit vector into 4 scores (logits), one for each type of error in ERROR_TYPES
        self.error_layer = nn.Linear(hidden_dimension, len(ERROR_TYPES))

    def forward(self, syndrome):
        check_tensor("syndrome", syndrome, 2)
        number_of_nodes = self.stabilizer_ids.num_embeddings
        if syndrome.shape[1] != number_of_nodes:
            raise ValueError(f"syndrome must have {number_of_nodes} columns (one per stabilizer, plus the boundary stabilizer on the rotated surface code), but it has {syndrome.shape[1]}")
        if ((syndrome != 0) & (syndrome != 1)).any():
            raise ValueError("syndrome must only contain 0 and 1")

        # 1. syndrome -> initial stabilizer vectors
        # the syndrome has one row per run and one column per stabilizer (1 = fired) - the boundary stabilizer is always 1
        number_of_runs = syndrome.shape[0]
        fired = syndrome.float().unsqueeze(-1) # add a last dimension of size 1, so it can multiply each stabilizer's vector

        # stabilizers that did not fire get their coordinates, type and position set to 0
        coordinates = self.coordinates_mlp(self.stabilizer_coordinates * fired)
        types = self.type_layer(self.stabilizer_types * fired)
        positions = self.position_mlp(self.stabilizer_positions * fired)

        # the positional encodings and IDs are kept for every stabilizer, and copied once for each run
        positional_encodings = self.positional_encoding_mlp(self.stabilizer_positional_encodings.expand(number_of_runs, -1, -1))
        ids = self.stabilizer_ids.weight.expand(number_of_runs, -1, -1)

        # join the 5 pieces into one long vector for each stabilizer
        stabilizer_vectors = torch.cat([coordinates, types, positions, positional_encodings, ids], dim=-1)

        # flip the sign of the vectors of stabilizers that did not fire (+1 if fired, -1 if not)
        stabilizer_vectors = (2 * fired - 1) * stabilizer_vectors

        # combine the pieces into one vector of size hidden_dimension, then normalize it
        stabilizer_vectors = self.combine_norm(self.combine_layer(stabilizer_vectors))

        # 2. graph layers
        # each layer lets every stabilizer gather information from its neighbors, so after 4 layers it knows about stabilizers further away
        for layer in self.stabilizer_layers:
            stabilizer_vectors = layer(stabilizer_vectors, self.adjacency_matrix)

        # 3. average into qubit vectors
        # 1 for a used slot and 0 for an unused one - shape (2 types, qubits, 2 slots)
        mask = self.qubit_stabilizer_mask.float()

        # how many stabilizers of each type watch each qubit (1 or 2) - shape (2 types, qubits)
        counts = mask.sum(dim=-1)

        # pick out the vectors of the stabilizers watching each qubit - shape (runs, 2 types, qubits, 2 slots, hidden_dimension)
        watching_vectors = stabilizer_vectors[:, self.qubit_stabilizer_index]

        # average them, leaving out the unused slots - shape (runs, 2 types, qubits, hidden_dimension)
        # X-type and Z-type are averaged separately, because they detect different errors
        averages = (watching_vectors * mask[..., None]).sum(dim=-2) / counts[..., None]
        x_type_averages = averages[:, 0]
        z_type_averages = averages[:, 1]

        # the counts and IDs are the same in every run, so they are copied once for each run
        qubit_counts = counts.T.expand(number_of_runs, -1, -1) # shape (runs, qubits, 2)
        qubit_ids = self.qubit_ids.weight.expand(number_of_runs, -1, -1)

        # join the 4 pieces into one long vector for each qubit, then combine them with the mlp and normalize
        qubit_vectors = torch.cat([x_type_averages, z_type_averages, qubit_counts, qubit_ids], dim=-1)
        qubit_vectors = self.qubit_norm(self.qubit_mlp(qubit_vectors))

        # 4. transformer layers
        if self.qubit_transformer is not None:
            qubit_vectors = self.qubit_transformer(qubit_vectors)

        # 5. error logits for each qubit
        # shape (runs, qubits, 4) - softmax turns these into the probabilities of I, X, Z and Y (that happens later, in the decoder)
        return self.error_layer(qubit_vectors)

# and then actually building the model
def build_model(code, code_configuration):
    if not isinstance(code_configuration, dict):
        raise TypeError("code_configuration must be a dictionary")
    missing_keys = [key for key in ("hidden_dimension", "number_of_heads", "number_of_stabilizer_layers", "number_of_qubit_layers") if key not in code_configuration]
    if missing_keys:
        raise ValueError(f"code_configuration is missing {', '.join(missing_keys)}")
    return QubitErrorPredictor(
        code,
        hidden_dimension=code_configuration["hidden_dimension"],
        number_of_heads=code_configuration["number_of_heads"],
        number_of_stabilizer_layers=code_configuration["number_of_stabilizer_layers"],
        number_of_qubit_layers=code_configuration["number_of_qubit_layers"]
    )