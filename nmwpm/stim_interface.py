# This lets people use the ideal models with their own Stim circuits
# The network takes a syndrome: one bit per stabilizer, in the code's own order
# A Stim circuit instead gives detection events, numbered however the circuit was written, and its logical observables may be defined differently from the code's logical_errors
# So this works out, once per circuit:
#   which stabilizer each detector measures (so detection events can be turned into a syndrome)
#   how each observable of the circuit is made of the code's logical operators and stabilizers (so the decoder's answer can be turned into observable flips)
# Only circuits like the ones the models were trained on are accepted: one layer of single-qubit Pauli noise on the data qubits, with noiseless stabilizer measurements

import numpy as np
import stim

from .ideal.codes import CSSCode, RotatedSurfaceCode
from .ideal.decode import Decoder

# the noise channels a code-capacity circuit may use: single-qubit Pauli errors only
SINGLE_QUBIT_PAULI_CHANNELS = frozenset({"DEPOLARIZE1", "X_ERROR", "Y_ERROR", "Z_ERROR", "PAULI_CHANNEL_1"})

# the ideal decoder is run on this many runs at a time, so the memory does not run out (the same as ideal/evaluate.py)
RUNS_PER_NETWORK_CALL = 500

# a Stim circuit for one layer of noise on a code, the kind of circuit the ideal models decode:
#   1. a noiseless round measuring every stabilizer and the chosen logical operators (this puts the qubits into a state of the code)
#   2. one layer of noise on the data qubits (code.add_noise_to_circuit)
#   3. the same round of measurements again
#   4. one detector per stabilizer (did its measurement change between the two rounds?), with coordinates (x, y, type), type 0 = X, 1 = Z
#   5. one logical observable per logical operator
def code_capacity_circuit(code, probability_error, noise_model="depolarizing", basis="Z", bias=10.0, probability_x_error=1 / 3, probability_y_error=1 / 3, probability_z_error=1 / 3):
    if not isinstance(code, CSSCode):
        raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")
    noise = code.add_noise_to_circuit(probability_error, noise_model, bias, probability_x_error, probability_y_error, probability_z_error)

    # one measurement round: every stabilizer, then the logical operators of the basis
    logical_type = 0 if basis == "X" else 1
    products = []
    for stabilizer, qubits in enumerate(code.stabilizer_qubits):
        pauli = "X" if code.stabilizer_type[stabilizer] == 0 else "Z"
        products.append("*".join(f"{pauli}{qubit}" for qubit in qubits))
    for logical in range(code.number_of_logical_errors):
        products.append("*".join(f"{basis}{qubit}" for qubit in np.flatnonzero(code.logical_errors[logical_type][logical])))
    measurement_round = stim.Circuit("MPP " + " ".join(products))
    measurements_per_round = len(products)

    circuit = stim.Circuit()
    circuit += measurement_round
    circuit.append("TICK")
    circuit += noise
    circuit.append("TICK")
    circuit += measurement_round

    # stim.target_rec(-k) is the k-th last measurement, so the same measurement in the two rounds is measurements_per_round apart
    for stabilizer in range(code.number_of_stabilizers):
        x, y = code.stabilizer_coordinates[stabilizer]
        circuit.append("DETECTOR", [stim.target_rec(stabilizer - measurements_per_round), stim.target_rec(stabilizer - 2 * measurements_per_round)], [float(x), float(y), float(code.stabilizer_type[stabilizer])])
    for logical in range(code.number_of_logical_errors):
        measurement = code.number_of_stabilizers + logical
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(measurement - measurements_per_round), stim.target_rec(measurement - 2 * measurements_per_round)], logical)
    return circuit

# solves solution @ matrix = target over GF(2) (bits, where 1 + 1 = 0), or returns None if there is no solution
# this is how an observable is written as a combination of the code's logical operators and stabilizers
# it is Gaussian elimination on [matrix^T | target], where adding rows is XOR
def solve_mod_2(matrix, target):
    matrix, target = np.asarray(matrix), np.asarray(target)
    if matrix.ndim != 2 or target.shape != (matrix.shape[1],):
        raise ValueError(f"matrix must be 2-dimensional and target must have {matrix.shape[1] if matrix.ndim == 2 else '?'} values")
    number_of_rows, number_of_columns = matrix.shape
    augmented = np.concatenate([matrix.T.astype(np.uint8) % 2, (target.astype(np.uint8) % 2)[:, None]], axis=1)
    pivot_columns = []
    row = 0
    for column in range(number_of_rows):
        ones = np.flatnonzero(augmented[row:, column])
        if ones.size == 0:
            continue
        # move a row with a 1 in this column up, then clear this column in every other row
        pivot_row = row + ones[0]
        augmented[[row, pivot_row]] = augmented[[pivot_row, row]]
        other_rows = np.flatnonzero(augmented[:, column])
        augmented[other_rows[other_rows != row]] ^= augmented[row]
        pivot_columns.append(column)
        row += 1
        if row == number_of_columns:
            break
    # a leftover row of the form [0 ... 0 | 1] means 0 = 1: no solution
    if augmented[row:, -1].any():
        return None
    solution = np.zeros(number_of_rows, dtype=np.uint8)
    for pivot, column in enumerate(pivot_columns):
        solution[column] = augmented[pivot, -1]
    return solution

# the rank of a 0/1 matrix over GF(2) - how many of its rows are independent
def rank_mod_2(matrix):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2-dimensional")
    matrix = matrix.astype(np.uint8) % 2
    rank = 0
    for column in range(matrix.shape[1]):
        ones = np.flatnonzero(matrix[rank:, column])
        if ones.size == 0:
            continue
        pivot_row = rank + ones[0]
        matrix[[rank, pivot_row]] = matrix[[pivot_row, rank]]
        other_rows = np.flatnonzero(matrix[:, column])
        matrix[other_rows[other_rows != rank]] ^= matrix[rank]
        rank += 1
        if rank == matrix.shape[0]:
            break
    return rank

# maps a code-capacity Stim circuit onto a code's stabilizers and logical operators
# it works this out by experiment, once: it puts an X error, then a Z error, on each data qubit at the circuit's noise layer, and simulates the circuit without noise
#   a detector that X errors flip on exactly the qubits of a Z stabilizer is that stabilizer (and the same for Z errors and X stabilizers)
#   the observables each error flips say how each observable is made of the code's logical operators and stabilizers
# qubit_map: {circuit qubit: code qubit}, for circuits that number the data qubits differently from the code (default: the same numbers)
class StimTokenizer:
    def __init__(self, code, circuit, qubit_map=None):
        if not isinstance(code, CSSCode):
            raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("circuit must be a stim.Circuit")
        if qubit_map is not None and not isinstance(qubit_map, dict):
            raise TypeError("qubit_map must be a dictionary {circuit qubit: code qubit}")
        self.code = code
        number_of_qubits = code.number_of_qubits
        flat_circuit = circuit.flattened()

        # 1. which circuit qubit is each code qubit, and the parts of the circuit before and after the noise layer
        code_to_circuit_qubit = self.invert_qubit_map(qubit_map, number_of_qubits, flat_circuit.num_qubits)
        before_noise, after_noise = self.split_at_noise(flat_circuit, set(code_to_circuit_qubit.values()))
        circuit.detector_error_model(allow_gauge_detectors=False, approximate_disjoint_errors=True)

        # 2. the experiment: run q gets an X error on code qubit q, run number_of_qubits + q gets a Z error on it
        number_of_circuit_qubits = max(flat_circuit.num_qubits, max(code_to_circuit_qubit.values()) + 1)
        simulator = stim.FlipSimulator(batch_size=2 * number_of_qubits, num_qubits=number_of_circuit_qubits, disable_stabilizer_randomization=True)
        simulator.do(before_noise.without_noise())
        for pauli, first_run in (("X", 0), ("Z", number_of_qubits)):
            errors = np.zeros((number_of_circuit_qubits, 2 * number_of_qubits), dtype=np.bool_)
            for code_qubit, circuit_qubit in code_to_circuit_qubit.items():
                errors[circuit_qubit, first_run + code_qubit] = True
            simulator.broadcast_pauli_errors(pauli=pauli, mask=errors)
        simulator.do(after_noise.without_noise())
        detector_flips = np.asarray(simulator.get_detector_flips(), dtype=np.uint8)      # (detectors, runs)
        observable_flips = np.asarray(simulator.get_observable_flips(), dtype=np.uint8)  # (observables, runs)

        # 3. read off the stabilizer of each detector, and the make-up of each observable
        self.number_of_detectors = detector_flips.shape[0]
        self.number_of_observables = observable_flips.shape[0]
        self.detector_to_stabilizer = self.map_detectors(detector_flips[:, :number_of_qubits], detector_flips[:, number_of_qubits:])
        self.logical_coefficients, self.syndrome_coefficients = self.decompose_observables(observable_flips[:, :number_of_qubits], observable_flips[:, number_of_qubits:])

    # check that every code qubit appears exactly once
    @staticmethod
    def invert_qubit_map(qubit_map, number_of_qubits, number_of_circuit_qubits):
        if qubit_map is None:
            if number_of_circuit_qubits < number_of_qubits:
                raise ValueError(f"the circuit has {number_of_circuit_qubits} qubits but the code has {number_of_qubits} data qubits - give a qubit_map")
            return {qubit: qubit for qubit in range(number_of_qubits)}
        code_to_circuit_qubit = {int(code_qubit): int(circuit_qubit) for circuit_qubit, code_qubit in qubit_map.items()}
        if sorted(code_to_circuit_qubit) != list(range(number_of_qubits)) or len(set(code_to_circuit_qubit.values())) != number_of_qubits:
            raise ValueError(f"qubit_map must map different circuit qubits onto every code qubit 0 to {number_of_qubits - 1} exactly once")
        return code_to_circuit_qubit

    # splits the circuit into the part before its noise layer and the part after it, and checks that it is a code-capacity circuit:
    #   measurements are noiseless, all noise is single-qubit Pauli noise on the data qubits, and it forms one layer (only TICKs in between)
    @staticmethod
    def split_at_noise(flat_circuit, data_qubits):
        noise_instructions = []
        for index, instruction in enumerate(flat_circuit):
            gate = stim.gate_data(instruction.name)
            if gate.produces_measurements:
                if any(argument != 0 for argument in instruction.gate_args_copy()):
                    raise ValueError(f"noisy measurement {instruction.name}{instruction.gate_args_copy()}: only code-capacity circuits (noiseless measurements) are supported")
            elif gate.is_noisy_gate:
                if instruction.name not in SINGLE_QUBIT_PAULI_CHANNELS:
                    raise ValueError(f"unsupported noise channel {instruction.name}: only {sorted(SINGLE_QUBIT_PAULI_CHANNELS)} are allowed")
                targets = {target.value for target in instruction.targets_copy()}
                if not targets <= data_qubits:
                    raise ValueError(f"{instruction.name} acts on qubits {sorted(targets - data_qubits)}, which are not data qubits")
                noise_instructions.append(index)
        if not noise_instructions:
            raise ValueError("the circuit has no noise, so there is nothing to decode")
        first, last = noise_instructions[0], noise_instructions[-1]
        for index in range(first, last + 1):
            if index not in noise_instructions and flat_circuit[index].name != "TICK":
                raise ValueError(f"all noise must form one layer (only TICKs between the noise channels), but {flat_circuit[index].name} is inside it")

        before_noise, after_noise = stim.Circuit(), stim.Circuit()
        for index, instruction in enumerate(flat_circuit):
            if index < first:
                before_noise.append(instruction)
            elif index > last:
                after_noise.append(instruction)
        return before_noise, after_noise

    # the stabilizer each detector measures - the one whose qubits are exactly the qubits whose errors flip the detector (-1 for a detector no error flips)
    def map_detectors(self, flips_from_x_errors, flips_from_z_errors):
        code = self.code
        stabilizer_lookup = {}
        for stabilizer, qubits in enumerate(code.stabilizer_qubits):
            stabilizer_lookup.setdefault((int(code.stabilizer_type[stabilizer]), frozenset(int(qubit) for qubit in qubits)), stabilizer)
        detector_to_stabilizer = np.full(flips_from_x_errors.shape[0], -1, dtype=np.int64)
        for detector in range(flips_from_x_errors.shape[0]):
            x_qubits, z_qubits = np.flatnonzero(flips_from_x_errors[detector]), np.flatnonzero(flips_from_z_errors[detector])
            if x_qubits.size and z_qubits.size:
                raise ValueError(f"detector {detector} is flipped by both X and Z errors, so it is not a stabilizer of this code")
            if not x_qubits.size and not z_qubits.size:
                continue # never flipped by an error on the data qubits
            # X errors flip Z-type (1) stabilizers, Z errors flip X-type (0) stabilizers
            key = (1, frozenset(x_qubits.tolist())) if x_qubits.size else (0, frozenset(z_qubits.tolist()))
            if key not in stabilizer_lookup:
                raise ValueError(f"detector {detector} measures a {'Z' if key[0] == 1 else 'X'} product on qubits {sorted(key[1])}, which is not a stabilizer of this code")
            detector_to_stabilizer[detector] = stabilizer_lookup[key]
        return detector_to_stabilizer

    # writes each observable as a combination of the code's logical operators and stabilizers
    # observable k is flipped by Z errors on the qubits of flips_from_z_errors[k]: that pattern is written as (some X logical operators) + (some X stabilizers),
    # and the same for X errors with Z logical operators and Z stabilizers
    # then for any correction that fits the syndrome, the observable flips if (the logical operators it flips) + (the stabilizers in the syndrome) is odd
    def decompose_observables(self, flips_from_x_errors, flips_from_z_errors):
        code = self.code
        number_of_logicals = code.number_of_logical_errors
        logical_coefficients = np.zeros((flips_from_x_errors.shape[0], 2 * number_of_logicals), dtype=np.uint8)
        syndrome_coefficients = np.zeros((flips_from_x_errors.shape[0], code.number_of_stabilizers), dtype=np.uint8)
        for observable in range(flips_from_x_errors.shape[0]):
            for stabilizer_type, flips in ((0, flips_from_z_errors[observable]), (1, flips_from_x_errors[observable])):
                stabilizers = np.flatnonzero(code.stabilizer_type == stabilizer_type)
                solution = solve_mod_2(np.concatenate([code.logical_errors[stabilizer_type], code.stabilizer_matrix[stabilizers]], axis=0), flips)
                if solution is None:
                    raise ValueError(f"observable {observable} is not a logical operator of this code (it does not commute with every stabilizer)")
                logical_coefficients[observable, stabilizer_type * number_of_logicals:(stabilizer_type + 1) * number_of_logicals] = solution[:number_of_logicals]
                syndrome_coefficients[observable, stabilizers] ^= solution[number_of_logicals:]
        return logical_coefficients, syndrome_coefficients

    # detection events (one row per run, one column per detector) -> syndromes (one column per stabilizer, in the code's order)
    def syndromes(self, detection_events):
        detection_events = np.asarray(detection_events)
        if detection_events.ndim != 2 or detection_events.shape[1] != self.number_of_detectors:
            raise ValueError(f"detection_events must have one row per run and {self.number_of_detectors} columns, but it has shape {detection_events.shape}")
        syndromes = np.zeros((detection_events.shape[0], self.code.number_of_stabilizers), dtype=np.uint8)
        mapped = np.flatnonzero(self.detector_to_stabilizer >= 0)
        syndromes[:, self.detector_to_stabilizer[mapped]] = detection_events[:, mapped]
        return syndromes

# finds the qubit_map for one of Stim's generated rotated surface code circuits (surface_code:rotated_memory_x or _z with rounds = 1 and only data noise)
# their data qubits sit on an L x L grid of QUBIT_COORDS, and the code numbers qubit (row, column) as row * L + column
# the grid can be turned or flipped (8 ways), so each is tried and the first one under which every detector matches a stabilizer is returned
def grid_qubit_map(code, circuit):
    if not isinstance(code, RotatedSurfaceCode):
        raise TypeError("grid_qubit_map only works for a RotatedSurfaceCode")
    if not isinstance(circuit, stim.Circuit):
        raise TypeError("circuit must be a stim.Circuit")
    lattice_size = code.distance
    coordinates = circuit.get_final_qubit_coordinates()

    # the data qubits are the ones the noise acts on
    data_qubits = set()
    for instruction in circuit.flattened():
        if instruction.name in SINGLE_QUBIT_PAULI_CHANNELS:
            data_qubits |= {target.value for target in instruction.targets_copy()}
    if len(data_qubits) != lattice_size * lattice_size or any(qubit not in coordinates or len(coordinates[qubit]) < 2 for qubit in data_qubits):
        raise ValueError(f"the circuit must have {lattice_size * lattice_size} noisy data qubits with QUBIT_COORDS")
    x_values = sorted({coordinates[qubit][0] for qubit in data_qubits})
    y_values = sorted({coordinates[qubit][1] for qubit in data_qubits})
    if len(x_values) != lattice_size or len(y_values) != lattice_size:
        raise ValueError("the data qubit coordinates do not form an L x L grid")

    last = lattice_size - 1
    symmetries = [lambda row, column: (row, column), lambda row, column: (column, row), lambda row, column: (last - row, column), lambda row, column: (row, last - column), lambda row, column: (last - row, last - column), lambda row, column: (column, last - row), lambda row, column: (last - column, row), lambda row, column: (last - column, last - row)]
    for symmetry in symmetries:
        qubit_map = {}
        for qubit in data_qubits:
            row, column = symmetry(y_values.index(coordinates[qubit][1]), x_values.index(coordinates[qubit][0]))
            qubit_map[qubit] = row * lattice_size + column
        try:
            StimTokenizer(code, circuit, qubit_map)
        except ValueError:
            continue
        return qubit_map
    raise ValueError("no way of turning or flipping the grid maps the circuit's detectors onto this code")

# maps a code-capacity detector error model onto a code's stabilizers and logical operators
# without the circuit, the experiment of StimTokenizer is not possible, so it needs:
#   exactly one detector per stabilizer, with the (x, y, type) coordinates code_capacity_circuit writes
#   every error to look like one single-qubit X, Y or Z error of the code
#   every single-qubit X and Z error to be (a combination of) errors in the model, so the observables can be worked out -
#   this rejects x_only and y_only noise, where that is not true and the observables can't be worked out uniquely
class DemTokenizer:
    def __init__(self, code, detector_error_model):
        if not isinstance(code, CSSCode):
            raise TypeError("code must be a ToricCode or a RotatedSurfaceCode")
        if not isinstance(detector_error_model, stim.DetectorErrorModel):
            raise TypeError("detector_error_model must be a stim.DetectorErrorModel")
        self.code = code
        self.number_of_detectors = detector_error_model.num_detectors
        self.number_of_observables = detector_error_model.num_observables
        if self.number_of_detectors != code.number_of_stabilizers:
            raise ValueError(f"the detector error model has {self.number_of_detectors} detectors but the code has {code.number_of_stabilizers} stabilizers (one detector per stabilizer is needed, as in code_capacity_circuit)")

        self.detector_to_stabilizer = self.map_detectors(detector_error_model)
        vector_of_syndrome, all_single_qubit_vectors = self.single_qubit_vectors()
        error_vectors, error_observable_flips = self.read_errors(detector_error_model, vector_of_syndrome)
        self.logical_coefficients, self.syndrome_coefficients = self.solve_observables(error_vectors, error_observable_flips, all_single_qubit_vectors)

    # stabilizer coordinates are multiples of 1/2, so twice them are whole numbers, which can be compared exactly
    @staticmethod
    def coordinate_key(x, y, stabilizer_type):
        return int(round(2 * x)), int(round(2 * y)), int(round(stabilizer_type))

    # the stabilizer each detector measures, read from its (x, y, type) coordinates
    def map_detectors(self, detector_error_model):
        code = self.code
        stabilizer_lookup = {self.coordinate_key(float(code.stabilizer_coordinates[stabilizer][0]), float(code.stabilizer_coordinates[stabilizer][1]), float(code.stabilizer_type[stabilizer])): stabilizer for stabilizer in range(code.number_of_stabilizers)}
        coordinates = detector_error_model.get_detector_coordinates()
        detector_to_stabilizer = np.full(self.number_of_detectors, -1, dtype=np.int64)
        for detector in range(self.number_of_detectors):
            detector_coordinates = coordinates.get(detector, [])
            if len(detector_coordinates) < 3:
                raise ValueError(f"detector {detector} has coordinates {list(detector_coordinates)}, but (x, y, type) as written by code_capacity_circuit are needed")
            key = self.coordinate_key(detector_coordinates[0], detector_coordinates[1], detector_coordinates[2])
            if key not in stabilizer_lookup:
                raise ValueError(f"detector {detector} at {list(detector_coordinates)} is not a stabilizer of this code")
            detector_to_stabilizer[detector] = stabilizer_lookup[key]
        if len(set(detector_to_stabilizer.tolist())) != self.number_of_detectors:
            raise ValueError("two detectors have the coordinates of the same stabilizer")
        return detector_to_stabilizer

    # every single-qubit X, Y and Z error of the code, described by its vector (the logical operators it flips, then its syndrome)
    # returns:
    #   vector_of_syndrome: syndrome (as a set of stabilizers) -> vector, or None if two errors with different logical flips have that syndrome
    #   all_single_qubit_vectors: the vectors of every single-qubit X and Z error (every Pauli error's vector is a combination of these)
    def single_qubit_vectors(self):
        code = self.code
        stabilizer_matrix = code.stabilizer_matrix.astype(np.int64)
        vector_of_syndrome = {}
        all_single_qubit_vectors = []
        for qubit in range(code.number_of_qubits):
            for has_x, has_z in ((1, 0), (0, 1), (1, 1)):
                x_errors = np.zeros((1, code.number_of_qubits), dtype=np.uint8)
                z_errors = np.zeros((1, code.number_of_qubits), dtype=np.uint8)
                x_errors[0, qubit], z_errors[0, qubit] = has_x, has_z
                # X errors flip Z-type (1) stabilizers, Z errors flip X-type (0) stabilizers
                syndrome = np.where(code.stabilizer_type == 1, stabilizer_matrix @ x_errors[0], stabilizer_matrix @ z_errors[0]) % 2
                vector = np.concatenate([code.error_parities(x_errors, z_errors)[0], syndrome]).astype(np.uint8)
                key = frozenset(np.flatnonzero(syndrome).tolist())
                known = vector_of_syndrome.get(key, vector)
                vector_of_syndrome[key] = vector if known is not None and (known == vector).all() else None
                if not (has_x and has_z):
                    all_single_qubit_vectors.append(vector)
        return vector_of_syndrome, np.array(all_single_qubit_vectors, dtype=np.uint8)

    # the vector of every error in the detector error model (it must be a single-qubit error of the code), and which observables it flips
    def read_errors(self, detector_error_model, vector_of_syndrome):
        error_vectors = []
        error_observable_flips = []
        for instruction in detector_error_model.flattened():
            if instruction.type != "error":
                continue
            stabilizers = set()
            observables = np.zeros(self.number_of_observables, dtype=np.uint8)
            for target in instruction.targets_copy():
                if target.is_relative_detector_id():
                    stabilizers ^= {int(self.detector_to_stabilizer[target.val])}
                elif target.is_logical_observable_id():
                    observables[target.val] ^= 1
            vector = vector_of_syndrome.get(frozenset(stabilizers))
            if vector is None:
                raise ValueError(f"the error {instruction} flips stabilizers {sorted(stabilizers)}, which is not the syndrome of a single-qubit Pauli error of this code (or is ambiguous): only code-capacity noise is supported")
            error_vectors.append(vector)
            error_observable_flips.append(observables)
        if not error_vectors:
            raise ValueError("the detector error model has no errors, so there is nothing to decode")
        return np.array(error_vectors, dtype=np.uint8), np.array(error_observable_flips, dtype=np.uint8).reshape(len(error_vectors), -1)

    # finds, for each observable, the coefficients with: flip = coefficients . (logical flips, syndrome), for every error in the model
    # the answer is only unique (and so right for every correction) if the errors' vectors span the vectors of every single-qubit X and Z error
    def solve_observables(self, error_vectors, error_observable_flips, all_single_qubit_vectors):
        number_of_logicals = self.code.number_of_logical_errors
        if rank_mod_2(error_vectors) != rank_mod_2(np.concatenate([error_vectors, all_single_qubit_vectors])):
            raise ValueError("the errors in this detector error model do not include every single-qubit X and Z error (e.g. x_only or y_only noise), so the observables can't be worked out from it")
        coefficients = np.zeros((self.number_of_observables, error_vectors.shape[1]), dtype=np.uint8)
        for observable in range(self.number_of_observables):
            solution = solve_mod_2(error_vectors.T, error_observable_flips[:, observable])
            if solution is None:
                raise ValueError(f"observable {observable} is not a logical operator of this code")
            coefficients[observable] = solution
        return coefficients[:, :2 * number_of_logicals], coefficients[:, 2 * number_of_logicals:]

    # detection events (one row per run, one column per detector) -> syndromes (one column per stabilizer, in the code's order)
    def syndromes(self, detection_events):
        detection_events = np.asarray(detection_events)
        if detection_events.ndim != 2 or detection_events.shape[1] != self.number_of_detectors:
            raise ValueError(f"detection_events must have one row per run and {self.number_of_detectors} columns, but it has shape {detection_events.shape}")
        syndromes = np.zeros((detection_events.shape[0], self.code.number_of_stabilizers), dtype=np.uint8)
        syndromes[:, self.detector_to_stabilizer] = detection_events
        return syndromes

# decodes the detection events of a circuit (or detector error model) with an ideal decoder
#   1. detection events -> syndromes, in the code's order (tokenizer)
#   2. syndromes -> which logical operators the correction flips (decoder), RUNS_PER_NETWORK_CALL runs at a time
#   3. logical flips -> observable flips: an observable flips if (the logical operators it is made of that flipped) + (the stabilizers it is made of that fired) is odd
def decode_detection_events(decoder, tokenizer, detection_events):
    if not isinstance(decoder, Decoder):
        raise TypeError("decoder must be an ideal Decoder")
    if not isinstance(tokenizer, (StimTokenizer, DemTokenizer)):
        raise TypeError("tokenizer must be a StimTokenizer or a DemTokenizer")
    if type(tokenizer.code) is not type(decoder.code) or tokenizer.code.distance != decoder.code.distance:
        raise ValueError("the tokenizer was made for a different code from the decoder's")
    # detection_events is checked by tokenizer.syndromes

    syndromes = tokenizer.syndromes(detection_events)
    logical_flips = np.zeros((syndromes.shape[0], 2 * decoder.code.number_of_logical_errors), dtype=np.uint8)
    for start in range(0, syndromes.shape[0], RUNS_PER_NETWORK_CALL):
        logical_flips[start:start + RUNS_PER_NETWORK_CALL] = decoder.decode_syndromes(syndromes[start:start + RUNS_PER_NETWORK_CALL])
    observable_flips = (logical_flips.astype(np.int64) @ tokenizer.logical_coefficients.T.astype(np.int64) + syndromes.astype(np.int64) @ tokenizer.syndrome_coefficients.T.astype(np.int64)) % 2
    return observable_flips.astype(np.bool_)
