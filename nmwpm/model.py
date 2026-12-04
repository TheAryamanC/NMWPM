import numpy as np
import torch
import torch.nn as nn

# This is the "neural" part of NMWPM
# The original paper authors used neural networks to predict the probability that each pair of fired stabilizers should be matched, which gives the edge weights
# My contribution is to instead directly predict the probability of a type of error (none, x, y, z) and then use these to set the edge weights of the graph for MWPM to find out where the errors came from

# First we need to explicitly define the predictions
ERROR_TYPES = ("I", "X", "Z", "Y") # I(dentity) is no error, Y is X and Z together

# Each qubit has two binary variables, whether it has an X error and whether it has a Z error (both means Y), so we need to convert these into a single index to determine the type of error from the tuple above
# This can easily be done by bitshifting
def qubit_targets(error_x, error_z):
    return np.asarray(error_x, np.int64) | (np.asarray(error_z, np.int64) << 1)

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
    # then the probabilities of each type of error are calculated for each qubit and the weights are calculated and handed off to standard MWPM

# we need some way of figuring out the position of each stabilizer
# from the original Attention Is All You Need paper - sinusoidal encoding
def generate_positional_encoding(positions, embedding_dimension):
    half_dimension = embedding_dimension // 2 # half to sine, half to cosine
    frequencies = 10000.0 ** (-torch.arange(half_dimension, dtype=torch.float32) * 2 / embedding_dimension)
    scaled_positions = positions[:, None] * frequencies[None, :]
    return torch.cat([torch.sin(scaled_positions), torch.cos(scaled_positions)], dim=1)

# the original authors used 4 graph layers + 2 transformer layers
# mlp used for feature transformations
def mlp(input_dimension, hidden_dimension, output_dimension):
    return nn.Sequential(
        nn.Linear(input_dimension, hidden_dimension),
        nn.ReLU(),
        nn.Linear(hidden_dimension, output_dimension)
    )

# this will be the graph layer which gives attention to neighboring stabilizers
class StabilizerAttentionLayer(nn.Module):
    def __init__(self, hidden_dimension, number_of_heads):
        super().__init__()

    def forward(self, stabilizer_vectors, adjacency_matrix):
        pass
        # this takes in a vector corresponding to each stabilizer and returns the updated vector

# this is the full network, which takes in the syndrome, runs the graph and transformer layers, and ends up with 4 logits for each qubit
class QubitErrorPredictor(nn.Module):
    def __init__(self, code, hidden_dimension, number_of_heads, number_of_stabilizer_layers, number_of_qubit_layers):
        super().__init__()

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
        # each fact is turned into a quarter-size vector (the mlp hidden size is also a quarter, as in the released models - the original paper uses hidden_dimension)
        self.coordinates_mlp = mlp(2, quarter_dimension, quarter_dimension)
        self.position_mlp = mlp(positions.shape[1], quarter_dimension, quarter_dimension)
        self.positional_encoding_mlp = mlp(positional_encoding_dimension, quarter_dimension, quarter_dimension)
        self.type_layer = nn.Linear(2, quarter_dimension) # there are only 2 types, so one linear layer is enough

        # a learned ID for each stabilizer (including the boundary one)
        self.stabilizer_ids = nn.Embedding(code.number_of_nodes, hidden_dimension)

        # all 5 pieces are combined into one vector, which is then normalized to keep the numbers stable during training
        self.combine_layer = nn.Linear(4 * quarter_dimension + hidden_dimension, hidden_dimension)
        self.combine_norm = nn.LayerNorm(hidden_dimension)

    def forward(self, syndrome):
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

        # 3. average into qubit vectors

        # 4. transformer layers

        # 5. error logits for each qubit

# and then actually building the model
def build_model(code, code_configuration):
    return QubitErrorPredictor(code, ...)