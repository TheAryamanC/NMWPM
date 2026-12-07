# This is the training part
# To do this, we need to (repeat this loop):
#   1. Sample errors
#   2. Train the neural net on these errors
#   3. Compute the loss & update the weights

import argparse
import os
import time

import numpy as np
import torch

from .codes import RotatedSurfaceCode, ToricCode, check_integer, check_real
from .model import build_model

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

# every batch gets its own random generator, made from (seed, epoch, batch number)
# so a batch is always the same no matter what happened before it - the same seed always gives exactly the same training run
# the generator first picks the error probability of the batch, then (in simulate_errors) the seed of the simulation
def batch_random_generator(seed, epoch, batch, error_probabilities):
    check_integer("seed", seed, 0)
    check_integer("epoch", epoch, 0)
    check_integer("batch", batch, 0)
    random_generator = np.random.default_rng(np.random.SeedSequence([seed, epoch, batch]))
    return random_generator, float(random_generator.choice(error_probabilities))

def main():
    # the settings of a training run, read from the command line
    # the defaults are the recipe of the small model: only --lattice-size and the noise settings usually need to be given
    parser = argparse.ArgumentParser(prog="nmwpm-train", description="Train the neural network that predicts the type of error on each qubit.")

    # the code and the errors
    parser.add_argument("--code", choices=["toric", "rotated"], default="rotated")
    parser.add_argument("--lattice-size", type=int, default=7, help="L, the code distance")
    parser.add_argument("--noise-model", choices=ToricCode.NOISE_MODELS, default="depolarizing")
    parser.add_argument("--bias", type=float, default=10.0, help="for biased noise: Z errors are this many times more likely")
    parser.add_argument("--probability-x-error", type=float, default=1 / 3, help="for pauli noise: relative weight of X errors")
    parser.add_argument("--probability-y-error", type=float, default=1 / 3, help="for pauli noise: relative weight of Y errors")
    parser.add_argument("--probability-z-error", type=float, default=1 / 3, help="for pauli noise: relative weight of Z errors")
    parser.add_argument("--minimum-probability-error", type=float, default=0.05, help="smallest error probability to train on")
    parser.add_argument("--maximum-probability-error", type=float, default=0.20, help="largest error probability to train on")
    parser.add_argument("--number-of-probabilities", type=int, default=9, help="number of evenly spaced error probabilities between the smallest and largest")

    # the network
    parser.add_argument("--hidden-dimension", type=int, default=16, help="size of the stabilizer and qubit vectors")
    parser.add_argument("--number-of-heads", type=int, default=4, help="number of attention heads")
    parser.add_argument("--number-of-stabilizer-layers", type=int, default=4, help="number of graph layers")
    parser.add_argument("--number-of-qubit-layers", type=int, default=2, help="number of transformer layers over the qubits")

    # the training
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batches-per-epoch", type=int, default=500)
    parser.add_argument("--runs-per-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--minimum-learning-rate", type=float, default=1e-5, help="learning rate at the end of training")
    parser.add_argument("--warmup-fraction", type=float, default=0.02, help="fraction of all steps used for the warm-up")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="model.pt", help="where to save the model")
    
    args = parser.parse_args()

    # the remaining inputs are checked by the functions that use them
    if not 0 < args.minimum_probability_error <= args.maximum_probability_error <= 1:
        parser.error("the error probabilities must satisfy 0 < minimum <= maximum <= 1")
    if not 0 < args.minimum_learning_rate <= args.learning_rate:
        parser.error("the learning rates must satisfy 0 < minimum <= learning rate")
    if not 0 < args.warmup_fraction <= 1:
        parser.error("--warmup-fraction must be between 0 (not included) and 1")

    # 1. set up the code and the network
    # the seed decides the network's starting weights (and the dropout), so it is set before the network is created
    torch.manual_seed(args.seed)
    code = ToricCode(args.lattice_size) if args.code == "toric" else RotatedSurfaceCode(args.lattice_size)

    # the configuration is saved with the model, so build_model can rebuild the same network from the file
    # its keys are the command line options, with _ instead of -
    configuration = {key: value for key, value in vars(args).items() if key not in ("device", "model")}
    model = build_model(code, configuration).to(args.device)
    number_of_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"{args.code} L={args.lattice_size}, {args.noise_model} noise, {number_of_parameters} parameters, training on {args.device}")

    # 2. set up the optimizer (Adam) and the learning rate schedule
    total_steps = args.epochs * args.batches_per_epoch
    warmup_steps = min(total_steps, max(1, round(args.warmup_fraction * total_steps)))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, total_steps, warmup_steps, args.minimum_learning_rate / args.learning_rate))

    # each batch uses one of these error probabilities, picked at random
    error_probabilities = np.linspace(args.minimum_probability_error, args.maximum_probability_error, args.number_of_probabilities)

    # 3. the training loop
    for epoch in range(args.epochs):
        start_time = time.time()
        total_loss = 0.0
        for batch in range(args.batches_per_epoch):
            # 1. sample errors
            random_generator, probability_error = batch_random_generator(args.seed, epoch, batch, error_probabilities)
            syndromes, true_error_types = simulate_errors(code, args.runs_per_batch, probability_error, random_generator, args.noise_model, args.bias, args.probability_x_error, args.probability_y_error, args.probability_z_error)

            # 2. and 3. compute the loss and the gradients, then update the weights and the learning rate
            optimizer.zero_grad()
            total_loss += backpropagation(model, code, syndromes, true_error_types, args.device)
            optimizer.step()
            scheduler.step()

        # save the model after every epoch
        # it is written to a temporary file first, so a crash while saving cannot damage the previous save
        temporary_path = args.model + ".tmp"
        torch.save({"model": model.state_dict(), "configuration": configuration, "epoch": epoch + 1}, temporary_path)
        os.replace(temporary_path, args.model)
        print(f"epoch {epoch + 1}/{args.epochs}  loss {total_loss / args.batches_per_epoch:.6f}  learning rate {scheduler.get_last_lr()[0]:.2e}  {time.time() - start_time:.1f}s", flush=True)

if __name__ == "__main__":
    main()
