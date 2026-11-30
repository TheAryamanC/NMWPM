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
    def __init__(self):
        super().__init__()

    def forward(self):
        pass

# this is the encoder which takes in the syndrome, determines the stabilizer vectors and applies the graph layers
class StabilizerEncoder(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self):
        pass

# this is the full network, which runs the encoder and applies the transformer layers, and ends up with 4 logits for each qubit
class QubitErrorPredictor(StabilizerEncoder):
    def __init__(self):
        super().__init__()

    def forward(self):
        pass

# and then actually building the model
def build_model(code, code_configuration):
    pass