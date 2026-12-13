# nmwpm

Neural minimum-weight perfect matching (Neural MWPM) decoders for surface codes, with pretrained models and Stim / sinter integration.

A graph neural network reads the syndrome and predicts how likely each error is for that run. Those probabilities become the edge weights of minimum-weight perfect matching (PyMatching), followed by a correlated second matching pass. The networks are trained on simulated errors, so the matching uses weights fitted to each syndrome rather than fixed prior weights.

This package is an improved version of Neural MWPM ([arXiv:2601.00242](https://arxiv.org/abs/2601.00242)), written for SPIE Quantum West.

## Features

- **Ideal (code-capacity) decoders**: rotated surface code and toric code, errors on data qubits only, perfect measurements. Depolarizing, biased, X-only, Y-only and custom Pauli noise.
- **Realistic (circuit-level) decoders**: Stim `surface_code:rotated_memory_z` / `rotated_memory_x` circuits with noisy gates, resets and measurements, decoded from the detector error model.
- **Pretrained models**: loaded by name, downloaded from the GitHub release and checked against a SHA-256 hash.
- **Stim interface**: runs the ideal models on your own Stim code-capacity circuits.
- **sinter decoders**: the pretrained models as custom decoders for `sinter.collect`.
- **Command-line tools**: for training, evaluation against PyMatching, and downloading models.

## Installation

Requires Python 3.10 or newer.

```bash
pip install nmwpm
```

With the sinter decoders:

```bash
pip install "nmwpm[sinter]"
```

From source (editable, for development):

```bash
git clone https://github.com/TheAryamanC/NMWPM
cd NMWPM
pip install -e ".[sinter]"
```

Dependencies: `numpy`, `scipy`, `torch`, `stim`, `pymatching` (2.3 or newer), and optionally `sinter`. For GPU support, install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)).

## Quick start

### Ideal noise, with a Stim circuit

```python
import numpy as np
from nmwpm.ideal.codes import RotatedSurfaceCode
from nmwpm.pretrained import load
from nmwpm.stim_interface import code_capacity_circuit, StimTokenizer, decode_detection_events

code = RotatedSurfaceCode(7)
circuit = code_capacity_circuit(code, 0.10)           # one layer of depolarizing noise, p = 0.10
tokenizer = StimTokenizer(code, circuit)              # maps the circuit's detectors and observables to the code
decoder = load("small", code="rotated", lattice_size=7)

detection_events, observable_flips = circuit.compile_detector_sampler().sample(10_000, separate_observables=True)
predictions = decode_detection_events(decoder, tokenizer, detection_events)
print("logical error rate:", np.any(predictions != observable_flips, axis=1).mean())
```

You can also decode syndromes directly in the code's own stabilizer order with `decoder.decode_syndromes(syndromes)`.

### Realistic (circuit-level) noise

```python
from nmwpm.pretrained import load_circuit
from nmwpm.realistic.circuits import build_circuit

error_probability = 0.008
circuit = build_circuit("z", 5, error_probability)    # rotated memory Z, distance 5, 5 rounds
decoder = load_circuit("small", basis="z", distance=5)

detection_events, observable_flips = circuit.compile_detector_sampler().sample(10_000, separate_observables=True)
predictions = decoder.decode_detection_events(detection_events, error_probability)
print("logical error rate:", (predictions != observable_flips[:, 0]).mean())
```

### sinter

```python
import sinter
from nmwpm.sinter_decoder import sinter_decoders

stats = sinter.collect(
    num_workers=4,
    tasks=tasks,                                      # your sinter.Task list
    decoders=["nmwpm-small", "pymatching"],
    custom_decoders=sinter_decoders(number_of_threads=1),
    max_shots=100_000,
)
```

`sinter_decoders()` gives four decoders: `nmwpm-small` and `nmwpm-large` (ideal), and `nmwpm-circuit-small` and `nmwpm-circuit-large` (realistic). They only accept circuits that match a released model:
- **Ideal decoders:** circuits from `code_capacity_circuit`.
- **Realistic decoders:** Stim rotated memory circuits with rounds equal to the distance and the same error probability on all four noise types.

## Pretrained models

There are two sizes of every model:

| Size | Ideal name | Realistic name | Hidden dimension | Parameters |
|---|---|---|---|---|
| `small` | `qubit16-deep` | `circuit16` | 16 | about 30,000 |
| `large` | `qubit128` | `circuit128` | 128 | about 1.6 to 1.7 million |

Available models:

| Setting | Code | Sizes | Noise |
|---|---|---|---|
| Ideal | rotated, L = 5, 7, 9 | small, large | `depolarizing` |
| Ideal | toric, L = 6, 8, 10 | small, large | `depolarizing` |
| Ideal | rotated, L = 7 | small, large | `biased10`, `biased100`, `pauli_xy`, `x_only`, `y_only` |
| Realistic | rotated memory Z and X, d = 3, 5, 7 | small, large | circuit-level, uniform p |

The package itself only holds a manifest of the models. With no `source`, `load` and `load_circuit` download the file from the GitHub release into a temporary folder, check its hash, and delete it after loading. To download the files once and reuse them:

```bash
nmwpm-models list                     # show every released model
nmwpm-models fetch ./models           # download all of them (or --name small / large)
```

```python
decoder = load("small", source="./models")
```

`device` can be `"cpu"` or `"cuda"`. By default the GPU is used if there is one.

## Command-line tools

| Command | What it does |
|---|---|
| `nmwpm-train` | Train an ideal model (`--code`, `--lattice-size`, `--noise-model`, ...) |
| `nmwpm-evaluate` | Compare ideal models with PyMatching and correlated PyMatching (McNemar test) |
| `nmwpm-train-circuit` | Train a realistic model (`--basis`, `--distance`, ...) |
| `nmwpm-evaluate-circuit` | Compare realistic models with PyMatching and correlated PyMatching (McNemar test) |
| `nmwpm-models` | List or download the released models |

Run any of them with `--help` for all options. For example, to train the small realistic model for memory Z at distance 5:

```bash
nmwpm-train-circuit --basis z --distance 5 --hidden-dimension 16 --model circuit16_z_d5.pt
nmwpm-evaluate-circuit --models circuit16_z_d5.pt --runs 100000
```

## License

MIT. See [LICENSE](https://github.com/TheAryamanC/NMWPM/blob/main/LICENSE).
