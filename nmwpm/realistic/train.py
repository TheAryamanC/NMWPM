# This is the training part for the circuit-level network
# The same loop as ideal/train.py (repeat this loop):
#   1. Sample errors
#   2. Train the neural net on these errors
#   3. Compute the loss & update the weights
# The difference: the network predicts whether each error from the detector error model happened (yes or no), instead of the type of error on each qubit

import argparse
import os
import time

import numpy as np
import torch

from .circuits import BASES, DetectorGraph, build_detector_error_model, check_integer, check_real
from .model import build_model

# 1. Sample errors
# simulate random errors in the circuit, and return what the network sees (the detection events) and what it should predict (which errors happened)
def simulate_errors(basis, distance, number_of_runs, probability_error, random_generator):
    # random_generator decides the seed of the simulation, so the same generator always gives the same batch
    if not isinstance(random_generator, np.random.Generator):
        raise TypeError("random_generator must be a numpy random generator (np.random.default_rng)")
    check_integer("number_of_runs", number_of_runs, 1)
    seed = int(random_generator.integers(2 ** 62))

    # the errors are in the same order as the detector graph's, which probability_of_each_error checks in main
    sampler = build_detector_error_model(basis, distance, probability_error).compile_sampler(seed=seed)
    detection_events, _, true_errors = sampler.sample(number_of_runs, return_errors=True)

    # detection_events: one row per run, one column per detector (True = fired)
    # true_errors: one row per run, one column per error (True = it happened)
    return detection_events, true_errors

# 2. Train the neural net on these errors and 3. compute the loss
def backpropagation(model, detection_events, true_errors, error_probabilities, device):
    detection_events, true_errors, error_probabilities = np.asarray(detection_events), np.asarray(true_errors), np.asarray(error_probabilities)
    if detection_events.ndim != 2:
        raise ValueError(f"detection_events must have one row per run and one column per detector, but it has shape {detection_events.shape}")
    if error_probabilities.ndim != 1:
        raise ValueError(f"error_probabilities must have one value per error, but it has shape {error_probabilities.shape}")
    if true_errors.shape != (detection_events.shape[0], error_probabilities.shape[0]):
        raise ValueError(f"true_errors must have shape ({detection_events.shape[0]}, {error_probabilities.shape[0]}), but it has shape {true_errors.shape}")
    # the rest (number of detectors and errors, only 0 and 1, probabilities between 0 and 1) is checked by the model

    network_input = torch.as_tensor(detection_events, dtype=torch.float32, device=device)
    true_errors = torch.as_tensor(true_errors, dtype=torch.float32, device=device)
    error_probabilities = torch.as_tensor(error_probabilities, dtype=torch.float64, device=device)

    # 1 logit for each error - shape (runs, errors)
    error_scores = model(network_input, error_probabilities)

    # binary cross-entropy is large when the network gives a low probability to an error that happened, or a high probability to one that didn't
    loss = torch.nn.functional.binary_cross_entropy_with_logits(error_scores, true_errors)
    loss.backward()

    with torch.no_grad():
        error_model_scores = torch.log(error_probabilities / (1 - error_probabilities)).float().expand_as(true_errors)
        error_model_loss = torch.nn.functional.binary_cross_entropy_with_logits(error_model_scores, true_errors)
    return loss.item(), error_model_loss.item()

# the code below is duplicated from ideal/train.py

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
    # the defaults are the recipe of the small model: only --basis and --distance usually need to be given
    parser = argparse.ArgumentParser(prog="nmwpm-train-circuit", description="Train the neural network that predicts which errors happened in a noisy surface code circuit.")

    # the circuit and the errors
    parser.add_argument("--basis", choices=BASES, default="z", help="the memory experiment: z stores a Z logical state, x stores an X logical state")
    parser.add_argument("--distance", type=int, default=3, help="the code distance (also the number of rounds)")
    parser.add_argument("--minimum-probability-error", type=float, default=0.004, help="smallest error probability to train on")
    parser.add_argument("--maximum-probability-error", type=float, default=0.012, help="largest error probability to train on")
    parser.add_argument("--number-of-probabilities", type=int, default=9, help="number of evenly spaced error probabilities between the smallest and largest")

    # the network
    parser.add_argument("--hidden-dimension", type=int, default=16, help="size of the detector and error vectors")
    parser.add_argument("--number-of-heads", type=int, default=4, help="number of attention heads")
    parser.add_argument("--number-of-detector-layers", type=int, default=4, help="number of graph layers over the detectors")
    parser.add_argument("--number-of-error-layers", type=int, default=2, help="number of message-passing layers over the errors")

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
    if not 0 < args.minimum_probability_error <= args.maximum_probability_error < 0.5:
        parser.error("the error probabilities must satisfy 0 < minimum <= maximum < 0.5")
    if not 0 < args.minimum_learning_rate <= args.learning_rate:
        parser.error("the learning rates must satisfy 0 < minimum <= learning rate")
    if not 0 < args.warmup_fraction <= 1:
        parser.error("--warmup-fraction must be between 0 (not included) and 1")

    # 1. set up the detector graph and the network
    # the seed decides the network's starting weights, so it is set before the network is created
    torch.manual_seed(args.seed)
    detector_graph = DetectorGraph(build_detector_error_model(args.basis, args.distance, args.maximum_probability_error), args.basis, args.distance)

    # the configuration is saved with the model, so build_model can rebuild the same network from the file
    # its keys are the command line options, with _ instead of -
    configuration = {key: value for key, value in vars(args).items() if key not in ("device", "model")}
    model = build_model(detector_graph, configuration).to(args.device)
    number_of_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"memory {args.basis} d={args.distance}, {detector_graph.number_of_detectors} detectors, {detector_graph.number_of_errors} errors, {number_of_parameters} parameters, training on {args.device}")

    # 2. set up the optimizer (Adam) and the learning rate schedule
    total_steps = args.epochs * args.batches_per_epoch
    warmup_steps = min(total_steps, max(1, round(args.warmup_fraction * total_steps)))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: learning_rate(step, total_steps, warmup_steps, args.minimum_learning_rate / args.learning_rate))

    # each batch uses one of these error probabilities, picked at random
    # the probability of every error at each of them is worked out once here, since the network needs them as an input
    error_probabilities = np.linspace(args.minimum_probability_error, args.maximum_probability_error, args.number_of_probabilities)
    probabilities_of_each_error = {float(probability_error): detector_graph.probability_of_each_error(float(probability_error)) for probability_error in error_probabilities}

    # 3. the training loop
    for epoch in range(args.epochs):
        start_time = time.time()
        total_loss = 0.0
        total_error_model_loss = 0.0
        for batch in range(args.batches_per_epoch):
            # 1. sample errors
            random_generator, probability_error = batch_random_generator(args.seed, epoch, batch, error_probabilities)
            detection_events, true_errors = simulate_errors(args.basis, args.distance, args.runs_per_batch, probability_error, random_generator)

            # 2. and 3. compute the loss and the gradients, then update the weights and the learning rate
            optimizer.zero_grad()
            loss, error_model_loss = backpropagation(model, detection_events, true_errors, probabilities_of_each_error[probability_error], args.device)
            optimizer.step()
            scheduler.step()
            total_loss += loss
            total_error_model_loss += error_model_loss

        # save the model after every epoch
        # it is written to a temporary file first, so a crash while saving cannot damage the previous save
        temporary_path = args.model + ".tmp"
        torch.save({"model": model.state_dict(), "configuration": configuration, "epoch": epoch + 1}, temporary_path)
        os.replace(temporary_path, args.model)

        # ratio = the network's loss / the detector error model's loss: below 1 means the network predicts better than the probabilities standard MWPM uses
        average_loss = total_loss / args.batches_per_epoch
        average_error_model_loss = total_error_model_loss / args.batches_per_epoch
        print(f"epoch {epoch + 1}/{args.epochs}  loss {average_loss:.6f}  error model loss {average_error_model_loss:.6f}  ratio {average_loss / average_error_model_loss:.4f}  learning rate {scheduler.get_last_lr()[0]:.2e}  {time.time() - start_time:.1f}s", flush=True)

if __name__ == "__main__":
    main()
