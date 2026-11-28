# This is the "neural" part of NMWPM
# The original paper authors used neural networks to directly predict edge weights
# My contribution is to instead directly predict the probability of a type of error (none, x, y, z) and then use these to produce the graph for MWPM to find out where the errors came from

# First we need to explicitly define the predictions
ERROR_TYPES = ("I", "X", "Z", "Y") # I(dentity) is no error, Y is X and Z together

# Because X and Z errors occur independently, we need to convert these two binary variables into a single index to determine the type of error from the tuple above
# This can easily be done by bitshifting
def qubit_targets(error_x, error_z):
    return np.asarray(error_x, np.int64) | (np.asarray(error_z, np.int64) << 1)