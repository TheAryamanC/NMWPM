# Now that we have the models, we need to take the output (probabilities) and hand then to a decoder that actually performs MWPM to do the error correction

import numpy as np

# probabilities are kept at least this far from 0 and 1, so the weight never needs log(0)
SMALLEST_PROBABILITY = 1e-7

# MWPM needs a weight for each qubit, and the network gives a probability that each qubit has an error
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
