# nmwpm: neural minimum-weight perfect matching decoders for surface codes
# The package has:
#   ideal/: decoders for code-capacity noise (errors on data qubits only, perfect measurements)
#   realistic/: decoders for circuit-level noise (Stim memory circuits, noisy measurements)
#   pretrained: loads the released models by name (from nmwpm.pretrained import load, load_circuit)
#   stim_interface: runs the ideal models on Stim circuits
#   sinter_decoder: the released models as sinter decoders

# the package version, also the version of the released models (pyproject.toml reads it from here)
__version__ = "1.0.0"
