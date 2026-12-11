# This is the evaluation part for the circuit-level models: how much better is the neural decoder than PyMatching?
# For each model, and each error probability:
#   1. simulate the circuit (the same runs for every decoder, so the comparison is fair)
#   2. decode them with the neural decoder and with 2 standard decoders
#   3. count the failures: runs where a decoder's answer differs from whether the logical observable really flipped
# The standard decoders are:
#   PyMatching: MWPM on the detector error model's own probabilities
#   PyMatching correlated: the same, with PyMatching's correlated matching (enable_correlations) - the same rule as the neural decoder, but with the detector error model's probabilities
# The results in the writeup are (100,000 runs per error probability, seed 0):
#   failures added up over p = 0.005 to 0.012
#   gain = how many fewer failures than a standard decoder (1 - neural failures / standard failures)
#   "beats PyMatching at all 84 points (exact McNemar test, p < 0.01)": every model, at every error probability, is significantly better
# The exact error probabilities of the writeup are lost (84 points = 12 models x 7 error probabilities, but 0.005 to 0.012 in steps of 0.001 is 8),
# so the default here is the 8 values from 0.005 to 0.012

import argparse
import glob

import numpy as np
import pymatching
import scipy.stats

from .circuits import build_circuit, build_detector_error_model, check_integer, check_real
from .decode import RUNS_PER_NETWORK_CALL, Decoder

DECODERS = ("neural", "pymatching", "pymatching_correlated")

# the threshold of the McNemar test: a difference counts as significant if its p-value is below this (as in the writeup)
SIGNIFICANCE_LEVEL = 0.01

# runs every decoder on the same simulated runs and returns, for each decoder, which runs it got wrong (True = failed)
def find_failures(decoder, probability_error, number_of_runs, seed):
    if not isinstance(decoder, Decoder):
        raise TypeError("decoder must be a Decoder")
    check_integer("number_of_runs", number_of_runs, 1)
    check_integer("seed", seed, 0)
    basis, distance = decoder.detector_graph.basis, decoder.detector_graph.distance

    # the detection events of each run, and whether the logical observable really flipped
    sampler = build_circuit(basis, distance, probability_error).compile_detector_sampler(seed=seed)
    detection_events, true_flips = sampler.sample(number_of_runs, separate_observables=True)
    true_flips = true_flips[:, 0].astype(np.uint8)

    predictions = {}
    predictions["neural"] = decoder.decode_detection_events(detection_events, probability_error)

    # the standard decoders read the graph straight from the detector error model
    detector_error_model = build_detector_error_model(basis, distance, probability_error)
    predictions["pymatching"] = pymatching.Matching.from_detector_error_model(detector_error_model).decode_batch(detection_events)[:, 0].astype(np.uint8)
    correlated_matching = pymatching.Matching.from_detector_error_model(detector_error_model, enable_correlations=True)
    predictions["pymatching_correlated"] = correlated_matching.decode_batch(detection_events, enable_correlations=True)[:, 0].astype(np.uint8)

    return {name: predictions[name] != true_flips for name in DECODERS}

# exact McNemar test: is decoder A really better or worse than decoder B on the same runs, or could the difference be luck?
# only the runs where exactly one of them failed matter: if they were equally good, each of those runs would be equally likely to be A's or B's failure (a fair coin)
# returns the p-value: the chance of a split at least this uneven if they were equally good (small = a real difference)
def mcnemar_p_value(failures_a, failures_b):
    failures_a, failures_b = np.asarray(failures_a, dtype=bool), np.asarray(failures_b, dtype=bool)
    if failures_a.shape != failures_b.shape or failures_a.ndim != 1:
        raise ValueError("failures_a and failures_b must be 1-dimensional and have the same shape")
    only_a_failed = int((failures_a & ~failures_b).sum())
    only_b_failed = int((failures_b & ~failures_a).sum())
    if only_a_failed + only_b_failed == 0:
        return 1.0
    return float(scipy.stats.binomtest(only_a_failed, only_a_failed + only_b_failed, 0.5).pvalue)

def main():
    parser = argparse.ArgumentParser(prog="nmwpm-evaluate-circuit", description="Compare trained circuit-level models with PyMatching.")
    parser.add_argument("--models", nargs="+", default=sorted(glob.glob("release/circuit*.pt")), help="model files (default: the circuit-level models in release/)")
    parser.add_argument("--error-probabilities", type=float, nargs="+", default=[0.005, 0.006, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012], help="error probabilities to test (default: 0.005 to 0.012)")
    parser.add_argument("--runs", type=int, default=100_000, help="number of runs for each error probability")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="where the network runs (default: the GPU if there is one)")
    parser.add_argument("--runs-per-network-call", type=int, default=RUNS_PER_NETWORK_CALL, help=f"how many runs are decoded at a time (default: {RUNS_PER_NETWORK_CALL}) - a larger GPU can use more")
    args = parser.parse_args()
    check_integer("--runs", args.runs, 1)
    check_integer("--seed", args.seed, 0)
    check_integer("--runs-per-network-call", args.runs_per_network_call, 1)
    for probability_error in args.error_probabilities:
        check_real("--error-probabilities", probability_error, 0.0, 0.5)
    if not args.models:
        parser.error("no model files given (and none found in release/)")

    # failure rates of each decoder, then the McNemar p-values of the neural decoder against each standard decoder
    print(f"{'model':40s} {'p':>6s} " + " ".join(f"{name:>22s}" for name in DECODERS) + " " + " ".join(f"{'p-value vs ' + name:>32s}" for name in DECODERS[1:]))
    for path in args.models:
        decoder = Decoder.load_from_model(path, args.device, args.runs_per_network_call)
        total_failures = dict.fromkeys(DECODERS, 0)
        significantly_better = dict.fromkeys(DECODERS[1:], 0)
        for probability_error in args.error_probabilities:
            # the seed depends only on --seed and p, so every model of the same basis and distance sees exactly the same runs
            seed = int(np.random.SeedSequence([args.seed, round(probability_error * 1_000_000)]).generate_state(1)[0])
            failures = find_failures(decoder, probability_error, args.runs, seed)
            p_values = {name: mcnemar_p_value(failures["neural"], failures[name]) for name in DECODERS[1:]}
            for name in DECODERS:
                total_failures[name] += int(failures[name].sum())
            for name in DECODERS[1:]:
                significantly_better[name] += int(p_values[name] < SIGNIFICANCE_LEVEL and failures["neural"].sum() < failures[name].sum())
            print(f"{path.split('/')[-1]:40s} {probability_error:6.4f} " + " ".join(f"{failures[name].mean():22.5f}" for name in DECODERS) + " " + " ".join(f"{p_values[name]:32.2e}" for name in DECODERS[1:]), flush=True)

        # gain of the neural decoder over each standard decoder, with all the error probabilities added up, and at how many of them it is significantly better
        gains = ", ".join(f"{100 * (1 - total_failures['neural'] / total_failures[name]):.1f}% vs {name}" if total_failures[name] else f"- vs {name}" for name in DECODERS[1:])
        better = ", ".join(f"{significantly_better[name]}/{len(args.error_probabilities)} vs {name}" for name in DECODERS[1:])
        print(f"{'':40s} fewer failures: {gains}; significantly better (p < {SIGNIFICANCE_LEVEL}) at {better}\n", flush=True)

if __name__ == "__main__":
    main()
