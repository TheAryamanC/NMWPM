# This is the evaluation part: how much better is the neural decoder than standard MWPM?
# For each model, and each error probability:
#   1. simulate errors (the same errors for every decoder, so the comparison is fair)
#   2. decode them with the neural decoder and with 3 standard decoders
#   3. count the failures: runs where a decoder's answer differs from the logical operators the true errors flipped
# The standard decoders are:
#   MWPM: every qubit gets the same weight, and X and Z errors are matched separately
#   correlated MWPM: our two-pass correlated matching (correlated_correction), using the noise model's probabilities instead of the network's
#   PyMatching correlated: PyMatching's own correlated matching (enable_correlations)
#
# The results in the writeup are (100,000 runs per error probability):
#   depolarizing models: failures added up over p = 0.08, 0.10, 0.12, 0.14 and 0.16
#   the other noise models (rotated L = 7): p = 0.07
# gain = how many fewer failures than a standard decoder (1 - neural failures / standard failures)
# The writeup averages 2 training seeds - the released models are seed 0 only, so the numbers will be close but not identical

import argparse
import glob

import numpy as np
import pymatching
import stim
import torch

from .codes import CSSCode, check_integer, check_real
from .decoder import Decoder, correlated_correction

# the network is run on this many runs at a time, so the GPU memory does not run out
RUNS_PER_NETWORK_CALL = 500

DECODERS = ("neural", "mwpm", "correlated_mwpm", "pymatching_correlated")

# the probability of an X, a Y and a Z error on each qubit, for a model's noise settings (the same as codes.add_noise_to_circuit)
def pauli_error_probabilities(configuration, probability_error):
    if not isinstance(configuration, dict):
        raise TypeError("configuration must be a dictionary")
    check_real("probability_error", probability_error, 0.0, 1.0)
    noise_model, bias = configuration["noise_model"], configuration["bias"]
    if noise_model == "depolarizing":
        return probability_error / 3, probability_error / 3, probability_error / 3
    if noise_model == "biased":
        return probability_error / (2 * (1 + bias)), probability_error / (2 * (1 + bias)), probability_error * bias / (1 + bias)
    if noise_model == "x_only":
        return probability_error, 0.0, 0.0
    if noise_model == "y_only":
        return 0.0, probability_error, 0.0
    total = configuration["probability_x_error"] + configuration["probability_y_error"] + configuration["probability_z_error"]
    if noise_model != "pauli":
        raise ValueError(f"unknown noise_model {noise_model!r}")
    return tuple(probability_error * configuration[key] / total for key in ("probability_x_error", "probability_y_error", "probability_z_error"))

# PyMatching's correlated matching needs a detector error model: a list of every possible error, which stabilizers it fires, and which logical operators it flips
# each stabilizer is one detector, and the logical operators are numbered like error_parities (X logical operators first, then Z)
# a Y error is written as its X part "^" its Z part, which is what lets PyMatching link the X and Z matchings
def pymatching_correlated_decoder(code, probability_x, probability_y, probability_z):
    if not isinstance(code, CSSCode):
        raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
    check_real("probability_x", probability_x, 0.0, 1.0)
    check_real("probability_y", probability_y, 0.0, 1.0)
    check_real("probability_z", probability_z, 0.0, 1.0)
    number_of_logical_errors = code.number_of_logical_errors
    def describe(stabilizer_type, qubit):
        detectors = [f"D{stabilizer}" for stabilizer in code.qubit_to_stabilizer[stabilizer_type][qubit]]
        if stabilizer_type == 1:   # Z-type stabilizers see the X part, which flips Z logical operators
            observables = [f"L{number_of_logical_errors + logical}" for logical in np.flatnonzero(code.logical_errors[1, :, qubit])]
        else:                      # X-type stabilizers see the Z part, which flips X logical operators
            observables = [f"L{logical}" for logical in np.flatnonzero(code.logical_errors[0, :, qubit])]
        return " ".join(detectors + observables)

    lines = [f"detector D{stabilizer}" for stabilizer in range(code.number_of_stabilizers)]
    lines += [f"logical_observable L{logical}" for logical in range(2 * number_of_logical_errors)]
    for qubit in range(code.number_of_qubits):
        if probability_x > 0:
            lines.append(f"error({probability_x}) {describe(1, qubit)}")
        if probability_z > 0:
            lines.append(f"error({probability_z}) {describe(0, qubit)}")
        if probability_y > 0:
            lines.append(f"error({probability_y}) {describe(1, qubit)} ^ {describe(0, qubit)}")
    return pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel("\n".join(lines)), enable_correlations=True)

# standard MWPM: every qubit has the same weight, and the X and Z errors are matched separately
def mwpm_logical_flips(code, syndromes):
    if not isinstance(code, CSSCode):
        raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
    syndromes = np.asarray(syndromes)
    if syndromes.ndim != 2 or syndromes.shape[1] != code.number_of_stabilizers:
        raise ValueError(f"syndromes must have one row per run and {code.number_of_stabilizers} columns, but it has shape {syndromes.shape}")
    corrections = {}
    for stabilizer_type in (0, 1):
        stabilizers = np.flatnonzero(code.stabilizer_type == stabilizer_type)
        matching = pymatching.Matching.from_check_matrix(code.stabilizer_matrix[stabilizers], faults_matrix=np.eye(code.number_of_qubits, dtype=np.uint8))
        corrections[stabilizer_type] = matching.decode_batch(syndromes[:, stabilizers])
    # Z-type stabilizers (type 1) give the X correction, X-type stabilizers (type 0) give the Z correction
    return code.error_parities(corrections[1], corrections[0])

# runs every decoder on the same simulated errors and counts how many runs each one gets wrong
def count_failures(decoder, configuration, probability_error, number_of_runs, seed):
    if not isinstance(decoder, Decoder):
        raise TypeError("decoder must be a Decoder")
    # the rest of the inputs are checked by pauli_error_probabilities and simulate_errors_in_circuit
    probability_x, probability_y, probability_z = pauli_error_probabilities(configuration, probability_error)
    code = decoder.code
    x_errors, z_errors, syndromes = code.simulate_errors_in_circuit(
        number_of_runs, probability_error, configuration["noise_model"], seed, configuration["bias"],
        configuration["probability_x_error"], configuration["probability_y_error"], configuration["probability_z_error"])
    true_flips = code.error_parities(x_errors, z_errors)

    predictions = {}
    # neural decoder, RUNS_PER_NETWORK_CALL runs at a time
    predictions["neural"] = np.concatenate([decoder.decode_syndromes(syndromes[start:start + RUNS_PER_NETWORK_CALL]) for start in range(0, number_of_runs, RUNS_PER_NETWORK_CALL)])
    predictions["mwpm"] = mwpm_logical_flips(code, syndromes)

    # correlated MWPM: the same two-pass matching as the neural decoder, but every qubit gets the noise model's probabilities
    noise_probabilities = np.tile([1 - probability_error, probability_x, probability_z, probability_y], (code.number_of_qubits, 1))
    predictions["correlated_mwpm"] = np.zeros_like(true_flips)
    for run in np.flatnonzero(syndromes.any(axis=1)):
        x_correction, z_correction = correlated_correction(code, syndromes[run], noise_probabilities)
        predictions["correlated_mwpm"][run] = code.error_parities(x_correction[None], z_correction[None])[0]

    matching = pymatching_correlated_decoder(code, probability_x, probability_y, probability_z)
    predictions["pymatching_correlated"] = matching.decode_batch(syndromes, enable_correlations=True).astype(np.uint8)

    # a run fails if any logical operator is predicted wrongly
    return {name: int((predictions[name] != true_flips).any(axis=1).sum()) for name in DECODERS}

def main():
    parser = argparse.ArgumentParser(prog="nmwpm-evaluate", description="Compare trained models with standard MWPM decoders.")
    parser.add_argument("--models", nargs="+", default=sorted(glob.glob("release/qubit*.pt")), help="model files (default: the code-capacity models in release/)")
    parser.add_argument("--error-probabilities", type=float, nargs="+", default=None, help="error probabilities to test (default: 0.08 to 0.16 for depolarizing models, 0.07 for the others, as in the writeup)")
    parser.add_argument("--runs", type=int, default=100_000, help="number of runs for each error probability")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    check_integer("--runs", args.runs, 1)
    check_integer("--seed", args.seed, 0)
    for probability_error in args.error_probabilities or []:
        check_real("--error-probabilities", probability_error, 0.0, 1.0)
    if not args.models:
        parser.error("no model files given (and none found in release/)")

    print(f"{'model':45s} {'p':>5s} " + " ".join(f"{name:>22s}" for name in DECODERS))
    for path in args.models:
        decoder = Decoder.load_from_model(path, args.device)
        configuration = decoder.configuration
        error_probabilities = args.error_probabilities or ([0.08, 0.10, 0.12, 0.14, 0.16] if configuration["noise_model"] == "depolarizing" else [0.07])

        total_failures = dict.fromkeys(DECODERS, 0)
        for probability_error in error_probabilities:
            # the seed depends only on --seed and p, so every model of the same code and noise sees exactly the same errors
            seed = int(np.random.SeedSequence([args.seed, round(probability_error * 1_000_000)]).generate_state(1)[0])
            failures = count_failures(decoder, configuration, probability_error, args.runs, seed)
            for name in DECODERS:
                total_failures[name] += failures[name]
            print(f"{path.split('/')[-1]:45s} {probability_error:5.3f} " + " ".join(f"{failures[name] / args.runs:22.5f}" for name in DECODERS), flush=True)

        # gain of the neural decoder over each standard decoder, with all the error probabilities added up
        gains = ", ".join(f"{100 * (1 - total_failures['neural'] / total_failures[name]):.1f}% vs {name}" if total_failures[name] else f"- vs {name}" for name in DECODERS[1:])
        print(f"{'':45s} fewer failures: {gains}\n", flush=True)

if __name__ == "__main__":
    main()
