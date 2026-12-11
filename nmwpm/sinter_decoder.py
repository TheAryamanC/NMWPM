# The models as sinter decoders
# sinter is Stim's tool for benchmarking decoders: it runs many circuits in parallel and collects logical error rates
# This lets people compare the neural decoders with the standard ones on their own circuits in one command:

# sinter only gives a decoder the detector error model of each circuit, so the decoders work out everything else from it:
#   ideal ("nmwpm-small" / "nmwpm-large"): the code and lattice size, from the number of detectors and their coordinates (see stim_interface.DemTokenizer) so only circuits made by stim_interface.code_capacity_circuit work, for a code and size with a released model
#   realistic ("nmwpm-circuit-small" / "nmwpm-circuit-large"): the basis and distance, by comparing the errors with each released model's circuit, and the error probability p, which must be the same for all four types of noise (the models were only trained on that) so only the circuits of realistic/circuits.build_circuit work, at a distance with a released model

import numpy as np
import scipy.optimize
import stim
import torch

from . import pretrained
from .ideal.codes import RotatedSurfaceCode, ToricCode, check_integer
from .realistic.circuits import build_detector_error_model
from .stim_interface import DemTokenizer, decode_detection_events

# sinter's base classes, if sinter is installed (otherwise plain classes, so this file still works without it)
try:
    import sinter
    DecoderBase, CompiledDecoderBase = sinter.Decoder, sinter.CompiledDecoder
except ImportError:
    DecoderBase, CompiledDecoderBase = object, object

# the codes that have one stabilizer per detector: rotated L x L has L^2 - 1 stabilizers, toric L x L has 2 L^2
def candidate_codes(number_of_detectors):
    check_integer("number_of_detectors", number_of_detectors, 0)
    codes = []
    lattice_size = int(round((number_of_detectors + 1) ** 0.5))
    if lattice_size >= 3 and lattice_size % 2 == 1 and lattice_size * lattice_size - 1 == number_of_detectors:
        codes.append(RotatedSurfaceCode(lattice_size))
    lattice_size = int(round((number_of_detectors / 2) ** 0.5))
    if lattice_size >= 2 and lattice_size % 2 == 0 and 2 * lattice_size * lattice_size == number_of_detectors:
        codes.append(ToricCode(lattice_size))
    return codes

# the detectors and observables of every error line of a detector error model, without the probabilities
# two models with the same list have the same errors in the same order
def error_targets(detector_error_model):
    return [instruction.targets_copy() for instruction in detector_error_model.flattened() if instruction.type == "error"]

# sinter gives decoders detection events packed into bits (8 per byte, little-endian), and wants the predictions back packed the same way
def unpack_detection_events(bit_packed_detection_events, number_of_detectors):
    return np.unpackbits(np.asarray(bit_packed_detection_events, dtype=np.uint8), axis=1, bitorder="little")[:, :number_of_detectors]

def pack_predictions(predictions):
    return np.packbits(np.asarray(predictions, dtype=np.uint8), axis=1, bitorder="little")

# an ideal decoder bound to one detector error model (what sinter's compile_decoder_for_dem returns)
class CompiledSinterDecoder(CompiledDecoderBase):
    def __init__(self, decoder, tokenizer):
        self.decoder = decoder
        self.tokenizer = tokenizer

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        detection_events = unpack_detection_events(bit_packed_detection_event_data, self.tokenizer.number_of_detectors)
        return pack_predictions(decode_detection_events(self.decoder, self.tokenizer, detection_events))

# a released ideal model as a sinter decoder
#   model: "small" or "large" (or a model name) - the code and lattice size are read from each detector error model
#   noise: the noise the model was trained on (see pretrained.load)
#   device: where the network runs (by default the CPU, since sinter runs one decoder in each of its worker processes)
#   source: a folder holding the model files (by default they are downloaded from the GitHub release - see pretrained.py)
#   number_of_threads: if given, torch uses this many CPU threads - 1 stops many sinter workers from overloading the CPU
class SinterDecoder(DecoderBase):
    def __init__(self, model="small", noise="depolarizing", device="cpu", source=None, number_of_threads=None):
        if not isinstance(model, str) or not isinstance(noise, str):
            raise TypeError("model and noise must be strings")
        if number_of_threads is not None:
            check_integer("number_of_threads", number_of_threads, 1)
        self.model = model
        self.noise = noise
        self.device = device
        self.source = source
        self.number_of_threads = number_of_threads
        self.decoders = {} # (code, lattice size) -> loaded decoder, so a model is only loaded once

    # sinter copies decoders into its worker processes - the loaded models are left out, so each worker loads its own
    def __getstate__(self):
        state = dict(self.__dict__)
        state["decoders"] = {}
        return state

    # the code (and its tokenizer) of a detector error model: the one candidate code whose stabilizers match the detectors
    def match_code(self, detector_error_model):
        problems = []
        matches = []
        for code in candidate_codes(detector_error_model.num_detectors):
            try:
                matches.append((code, DemTokenizer(code, detector_error_model)))
            except ValueError as error:
                problems.append(f"{type(code).__name__} L={code.distance}: {error}")
        if len(matches) == 1:
            return matches[0]
        if not matches:
            detail = "; ".join(problems) if problems else f"no rotated (L^2 - 1) or toric (2 L^2) code has {detector_error_model.num_detectors} stabilizers"
            raise ValueError(f"the ideal sinter decoder only accepts detector error models of stim_interface.code_capacity_circuit: {detail}")
        raise ValueError(f"the detector error model fits several codes ({[f'{type(code).__name__} L={code.distance}' for code, _ in matches]})")

    # sinter calls this once per circuit, with its detector error model
    def compile_decoder_for_dem(self, *, dem):
        if not isinstance(dem, stim.DetectorErrorModel):
            raise TypeError("dem must be a stim.DetectorErrorModel")
        if self.number_of_threads is not None:
            torch.set_num_threads(self.number_of_threads)
        code, tokenizer = self.match_code(dem)
        code_name = "toric" if isinstance(code, ToricCode) else "rotated"
        key = (code_name, code.distance)
        if key not in self.decoders:
            try:
                self.decoders[key] = pretrained.load(self.model, code_name, code.distance, self.noise, self.device, self.source)
            except KeyError as error:
                raise ValueError(str(error.args[0])) from None
        return CompiledSinterDecoder(self.decoders[key], tokenizer)

# a realistic decoder bound to one detector error model and its error probability
class CompiledCircuitSinterDecoder(CompiledDecoderBase):
    def __init__(self, decoder, error_probability):
        self.decoder = decoder
        self.error_probability = error_probability

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data):
        detection_events = unpack_detection_events(bit_packed_detection_event_data, self.decoder.detector_graph.number_of_detectors)
        # the circuits have one logical observable, so the predictions are one column
        return pack_predictions(self.decoder.decode_detection_events(detection_events, self.error_probability)[:, None])

# the error probability p of a detector error model from realistic/circuits.build_circuit
# the probability of each error grows with p, so p is found from the first error's probability (scipy's root finder),
# then every error's probability is checked against the circuit at that p - if they don't all match, the noise is not the same for all four types
def uniform_error_probability(detector_graph, detector_error_model):
    probabilities = np.array([instruction.args_copy()[0] for instruction in detector_error_model.flattened() if instruction.type == "error"], dtype=np.float64)
    def first_error_probability(error_probability):
        return detector_graph.probability_of_each_error(error_probability)[0]
    lowest, highest = 1e-7, 0.25
    if not first_error_probability(lowest) <= probabilities[0] <= first_error_probability(highest):
        raise ValueError("the error probabilities of the detector error model are outside what the circuit gives for p between 1e-7 and 0.25")
    error_probability = float(scipy.optimize.brentq(lambda p: first_error_probability(p) - probabilities[0], lowest, highest, xtol=1e-15, rtol=1e-12))
    if not np.allclose(detector_graph.probability_of_each_error(error_probability), probabilities, rtol=1e-6, atol=0.0):
        raise ValueError("the detector error model has the right errors, but its noise is not the same for all four types (after_clifford_depolarization, before_round_data_depolarization, before_measure_flip_probability and after_reset_flip_probability must be equal)")
    return error_probability

# a released realistic model as a sinter decoder
#   model: "small" or "large" (or a model name) - the basis and distance are read from each detector error model
#   device, source, number_of_threads: as for SinterDecoder
#   runs_per_network_call: how many runs are decoded at a time (see realistic/decode.py)
class CircuitSinterDecoder(DecoderBase):
    def __init__(self, model="small", device="cpu", source=None, number_of_threads=None, runs_per_network_call=pretrained.RUNS_PER_NETWORK_CALL):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        if number_of_threads is not None:
            check_integer("number_of_threads", number_of_threads, 1)
        check_integer("runs_per_network_call", runs_per_network_call, 1)
        self.model = model
        self.device = device
        self.source = source
        self.number_of_threads = number_of_threads
        self.runs_per_network_call = runs_per_network_call
        self.decoders = {} # (basis, distance) -> loaded decoder, so a model is only loaded once

    # sinter copies decoders into its worker processes - the loaded models are left out, so each worker loads its own
    def __getstate__(self):
        state = dict(self.__dict__)
        state["decoders"] = {}
        return state

    # the (basis, distance) of the released model whose circuit has exactly the errors of this detector error model
    def match_circuit(self, detector_error_model):
        names = pretrained.ALIASES.get(self.model, (self.model,))
        released = sorted({(model["basis"], model["distance"]) for model in pretrained.manifest() if model["setting"] == "realistic" and model["name"] in names})
        if not released:
            raise ValueError(f"no released realistic model {self.model!r}")
        targets = error_targets(detector_error_model)
        for basis, distance in released:
            # the errors of the circuit don't depend on p, so any p works for the comparison
            reference = build_detector_error_model(basis, distance, 0.01)
            if reference.num_detectors == detector_error_model.num_detectors and error_targets(reference) == targets:
                return basis, distance
        raise ValueError(f"the realistic sinter decoder only accepts the detector error models of realistic/circuits.build_circuit (Stim's surface_code:rotated_memory_z or _x with rounds = distance and the same p for all four types of noise), at a released distance ({', '.join(f'memory {basis} d={distance}' for basis, distance in released)}) - this one is not one of them")

    # sinter calls this once per circuit, with its detector error model
    def compile_decoder_for_dem(self, *, dem):
        if not isinstance(dem, stim.DetectorErrorModel):
            raise TypeError("dem must be a stim.DetectorErrorModel")
        if self.number_of_threads is not None:
            torch.set_num_threads(self.number_of_threads)
        basis, distance = self.match_circuit(dem)
        if (basis, distance) not in self.decoders:
            self.decoders[(basis, distance)] = pretrained.load_circuit(self.model, basis, distance, self.device, self.source, self.runs_per_network_call)
        decoder = self.decoders[(basis, distance)]
        return CompiledCircuitSinterDecoder(decoder, uniform_error_probability(decoder.detector_graph, dem))

# the decoders to give sinter.collect(custom_decoders=...): "nmwpm-small" and "nmwpm-large" (ideal, depolarizing noise),
# and "nmwpm-circuit-small" and "nmwpm-circuit-large" (realistic)
def sinter_decoders(device="cpu", source=None, number_of_threads=None):
    decoders = {}
    for size in ("small", "large"):
        decoders[f"nmwpm-{size}"] = SinterDecoder(size, device=device, source=source, number_of_threads=number_of_threads)
        decoders[f"nmwpm-circuit-{size}"] = CircuitSinterDecoder(size, device=device, source=source, number_of_threads=number_of_threads)
    return decoders
