# Loads the released models by name, so people don't need to train their own
# There are two sizes of each model:
#   "small": qubit16-deep (ideal) / circuit16 (realistic) - hidden dimension 16, about 30,000 parameters
#   "large": qubit128 (ideal) / circuit128 (realistic) - hidden dimension 128, about 1.6 to 1.7 million parameters
# The ideal models exist for rotated L = 5, 7, 9 and toric L = 6, 8, 10 with depolarizing noise, and for rotated L = 7 with 5 other noise models
# The realistic models exist for memory z and x at distance 3, 5 and 7

# The model files are not inside the Python package - the package only has the manifest which lists every model with its SHA-256 hash
# A model file comes from one of two places, and its hash is always checked:
#   1. a folder holding the files
#   2. otherwise, the GitHub release of this version

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from . import __version__
from .ideal.decode import Decoder
from .realistic.decode import RUNS_PER_NETWORK_CALL, Decoder as CircuitDecoder

# the version of the models in the manifest (the package version), and where its GitHub release keeps the files
RELEASE_VERSION = __version__
GITHUB_URL = f"https://github.com/TheAryamanC/NMWPM/releases/download/v{RELEASE_VERSION}/"

# the short names of the two sizes: the ideal model's name, then the realistic one's
ALIASES = {"small": ("qubit16-deep", "circuit16"), "large": ("qubit128", "circuit128")}

MANIFEST_PATH = Path(__file__).resolve().parent / "pretrained_manifest.json"

# every released model, from the manifest
# each entry has: name, setting ("ideal" or "realistic"), file, sha256, bytes, parameters, and
#   ideal: code ("rotated" or "toric"), lattice_size, noise (e.g. "depolarizing", "biased10")
#   realistic: basis ("z" or "x"), distance
def manifest():
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if data["version"] != RELEASE_VERSION:
        raise RuntimeError(f"the manifest is for version {data['version']}, but this package is version {RELEASE_VERSION}")
    return data["models"]

# the manifest entry of the model called name (or "small" / "large") with these properties, e.g. find("small", code="rotated", lattice_size=7, noise="depolarizing")
def find(name, **properties):
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    names = ALIASES.get(name, (name,))
    models = manifest()
    for model in models:
        if model["name"] in names and all(model.get(key) == value for key, value in properties.items()):
            return model
    available = ", ".join(f"{model['name']} ({', '.join(f'{key} {value}' for key, value in model.items() if key in ('code', 'lattice_size', 'noise', 'basis', 'distance'))})" for model in models)
    raise KeyError(f"no released model {name!r} with {properties}; available: {available}")

# the SHA-256 hash of a file, read 1 MB at a time
def sha256_of_file(path):
    hash_function = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            hash_function.update(block)
    return hash_function.hexdigest()

# raises an error if the file is not exactly the one in the manifest (corrupt, or from another release)
def check_file(path, model):
    digest = sha256_of_file(path)
    if digest != model["sha256"]:
        raise ValueError(f"{path} has SHA-256 {digest}, but the manifest records {model['sha256']} for {model['file']}: the file is corrupt or from another release")
    return path

# downloads a model file from this version's GitHub release into folder and checks it
# it is written to a temporary file first, so a broken download never leaves a half-written model behind
def download(model, folder):
    target = Path(folder) / model["file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(dir=target.parent, suffix=".part")
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as output, urllib.request.urlopen(GITHUB_URL + model["file"]) as response:
            shutil.copyfileobj(response, output)
        check_file(temporary_path, model)
        temporary_path.replace(target)
    finally:
        temporary_path.unlink(missing_ok=True)
    return target

# loads a model file with load_function(path): from the folder source, or downloaded from the GitHub release into a temporary folder that is deleted afterwards
def load_model_file(model, source, load_function):
    if source is not None and not isinstance(source, str):
        raise TypeError("source must be a folder (a string)")
    if source:
        path = Path(source).expanduser() / model["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist")
        return load_function(str(check_file(path, model)))
    with tempfile.TemporaryDirectory() as temporary_folder:
        return load_function(str(download(model, temporary_folder)))

# loads a released ideal model as a ready ideal Decoder
#   name: "small" / "qubit16-deep" or "large" / "qubit128"
#   code, lattice_size: "rotated" (L = 5, 7, 9) or "toric" (L = 6, 8, 10)
#   noise: the noise it was trained on - "depolarizing", or at rotated L = 7 also "biased10", "biased100", "pauli_xy", "y_only", "x_only"
#   device: "cpu" or "cuda" (by default the GPU if there is one)
#   source: a folder holding the model files (by default they are downloaded from the GitHub release - see the top)
def load(name="small", code="rotated", lattice_size=7, noise="depolarizing", device=None, source=None):
    model = find(name, setting="ideal", code=code, lattice_size=lattice_size, noise=noise)
    return load_model_file(model, source, lambda path: Decoder.load_from_model(path, device))

# loads a released realistic (circuit-level) model as a ready realistic Decoder
#   name: "small" / "circuit16" or "large" / "circuit128"
#   basis, distance: memory "z" or "x", distance 3, 5 or 7 (with rounds = distance)
#   device, source: as for load
#   runs_per_network_call: how many runs are decoded at a time (see realistic/decode.py)
def load_circuit(name="small", basis="z", distance=5, device=None, source=None, runs_per_network_call=RUNS_PER_NETWORK_CALL):
    model = find(name, setting="realistic", basis=basis, distance=distance)
    return load_model_file(model, source, lambda path: CircuitDecoder.load_from_model(path, device, runs_per_network_call))

# the nmwpm-models command: list the released models, or download their files into a folder (to use as source, so they are only downloaded once)
def main():
    parser = argparse.ArgumentParser(prog="nmwpm-models", description="List the released models, or download their files from the GitHub release into a folder.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list the released models")
    fetch = commands.add_parser("fetch", help="download the model files into a folder")
    fetch.add_argument("folder", help="where to save the files")
    fetch.add_argument("--name", default=None, help="only this model name or size (small / large)")
    args = parser.parse_args()

    models = manifest()
    if args.command == "list":
        print(f"{'name':<14} {'setting':<10} {'code':<18} {'noise':<14} {'parameters':>10} {'MB':>6}  file")
        for model in models:
            code = f"{model['code']} L={model['lattice_size']}" if model["setting"] == "ideal" else f"memory {model['basis']} d={model['distance']}"
            print(f"{model['name']:<14} {model['setting']:<10} {code:<18} {model.get('noise', '-'):<14} {model['parameters']:>10} {model['bytes'] / 1e6:>6.2f}  {model['file']}")
        print(f"{len(models)} models, {sum(model['bytes'] for model in models) / 1e6:.1f} MB in total")
        return
    wanted = ALIASES.get(args.name, (args.name,)) if args.name else None
    for model in models:
        if wanted is None or model["name"] in wanted:
            print(download(model, args.folder))

if __name__ == "__main__":
    main()
