# This is the training part
# To do this, we need to (repeat this loop):
#   1. Sample errors
#   2. Train the neural net on these errors
#   3. Compute the loss & update the weights

import numpy as np
import torch

from .codes import check_integer, check_real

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

# 2. Train the neural net on these errors and 3. compute the loss
# runs the network on a batch, measures how wrong its predictions are (the loss), and works out how each weight should change to reduce it (the gradients)
# the weights themselves are updated afterwards, by the optimizer
def backpropagation(model, code, syndromes, true_errors, device):
    syndromes, true_errors = np.asarray(syndromes), np.asarray(true_errors)
    if syndromes.ndim != 2 or syndromes.shape[1] != code.number_of_stabilizers:
        raise ValueError(f"syndromes must have one row per run and {code.number_of_stabilizers} columns, but it has shape {syndromes.shape}")
    if true_errors.shape != (syndromes.shape[0], code.number_of_qubits):
        raise ValueError(f"true_errors must have shape ({syndromes.shape[0]}, {code.number_of_qubits}), but it has shape {true_errors.shape}")

    # the network expects one extra column for the boundary stabilizer on the rotated surface code, which is always 1 (fired)
    network_input = np.ones((syndromes.shape[0], code.number_of_nodes), dtype=np.int64)
    network_input[:, :code.number_of_stabilizers] = syndromes
    network_input = torch.as_tensor(network_input, device=device)
    true_errors = torch.as_tensor(true_errors, dtype=torch.long, device=device)

    # 4 scores for each qubit - shape (runs, qubits, 4)
    error_scores = model(network_input)

    # cross-entropy is large when the network gives a low probability to the true error type
    # it is computed for every qubit of every run, then averaged
    cross_entropy = torch.nn.functional.cross_entropy(error_scores.reshape(-1, error_scores.shape[-1]), true_errors.reshape(-1), reduction="none")
    loss = cross_entropy.sum() / true_errors.numel()

    # backward() works out the gradients and stores them in the model's weights, ready for the optimizer
    loss.backward()
    return loss.item()

# learning rate schedule: the learning rate is multiplied by this number at each step
# warm-up: for the first warmup_steps steps it rises in a straight line up to 1, so the random starting weights are not changed too fast
# cosine decay: then it falls along a cosine curve down to minimum_factor (minimum learning rate / learning rate), reached at the last step, so the final steps make only small adjustments
def learning_rate(step, total_steps, warmup_steps, minimum_factor):
    check_integer("total_steps", total_steps, 1)
    check_integer("warmup_steps", warmup_steps, 1)
    check_integer("step", step, 0)
    check_real("minimum_factor", minimum_factor, 0.0, 1.0)
    if warmup_steps > total_steps:
        raise ValueError("warmup_steps cannot be more than total_steps")

    # warm-up: step 0 gets 1/warmup_steps, and the last warm-up step gets 1
    if step < warmup_steps:
        return (step + 1) / warmup_steps

    # cosine decay: progress goes from just above 0 to 1 over the remaining steps (and stays at 1 if the training runs past total_steps)
    progress = min(1.0, (step - warmup_steps + 1) / max(1, total_steps - warmup_steps))
    return float(minimum_factor + (1.0 - minimum_factor) * 0.5 * (1.0 + np.cos(np.pi * progress)))
