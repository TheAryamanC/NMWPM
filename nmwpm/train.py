# This is the training part
# To do this, we need to (repeat this loop):
#   1. Sample errors
#   2. Train the neural net on these errors
#   3. Compute the loss & update the weights

import numpy as np

# The network predicts one of the types of error in model.ERROR_TYPES ("I", "X", "Z", "Y") for each qubit, so we need the correct answers in the same form
# Each qubit has two binary variables, whether it has an X error and whether it has a Z error (both means Y), so we convert these into a single index into ERROR_TYPES
# This can easily be done by bitshifting: I = 0, X = 1, Z = 2, Y = 3
def true_errors(x_errors, z_errors):
    x_errors, z_errors = np.asarray(x_errors), np.asarray(z_errors)
    if x_errors.shape != z_errors.shape:
        raise ValueError(f"x_errors and z_errors must have the same shape, but they have shapes {x_errors.shape} and {z_errors.shape}")
    if not (np.isin(x_errors, (0, 1)).all() and np.isin(z_errors, (0, 1)).all()):
        raise ValueError("x_errors and z_errors must only contain 0 and 1")
    return x_errors.astype(np.int64) | (z_errors.astype(np.int64) << 1)

# 1. Sample errors
# simulate random errors on the code, and return what the network sees (the syndromes) and what it should predict (the type of error on each qubit)
# runs with no fired stabilizers are kept - the network must learn to predict "no error" for those too
def simulate_errors(code, number_of_runs, probability_error, random_generator, noise_model="depolarizing", bias=10.0, probability_x_error=1/3, probability_y_error=1/3, probability_z_error=1/3):
    # random_generator decides the seed of the simulation, so the same generator always gives the same batch
    if not isinstance(random_generator, np.random.Generator):
        raise TypeError("random_generator must be a numpy random generator (np.random.default_rng)")
    seed = int(random_generator.integers(2 ** 48))

    # the rest of the inputs are checked by simulate_errors_in_circuit
    x_errors, z_errors, syndromes = code.simulate_errors_in_circuit(number_of_runs, probability_error, noise_model, seed, bias, probability_x_error, probability_y_error, probability_z_error)

    # syndromes: one row per run, one column per stabilizer (1 = fired)
    # targets: one row per run, one column per qubit (0 = I, 1 = X, 2 = Z, 3 = Y)
    return syndromes, true_errors(x_errors, z_errors)
