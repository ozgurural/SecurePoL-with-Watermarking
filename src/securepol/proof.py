"""The folder of a training run: what is shared with a verifier, and what the owner keeps.

proof/     settings, data hashes and checkpoints; give this to a verifier
private/   the watermark's key; keep it, and show it only to a verifier you trust
model.pt   the trained model
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .config import DEFAULTS
from .data import Examples, interval_hash

FORMAT = 2
CONTENT = {"config", "layout", "checkpoints", "data_sha256", "watermark_sha256", "base_model_sha256", "environment"}


class ProofError(ValueError):
    """The proof is missing, incomplete or not readable."""


class Run:
    def __init__(self, folder) -> None:
        self.folder = Path(folder)
        self.proof = self.folder / "proof"
        self.private = self.folder / "private" / "watermark.json"
        self.model = self.folder / "model.pt"
        self.metrics = self.folder / "metrics.csv"

    # Writing --------------------------------------------------------------------------------------------------

    def open(self, config: dict, examples: Examples, order, commitment: str, base: str | None, device) -> None:
        """Write everything that is known before the first training step."""
        if self.proof.exists():
            raise FileExistsError(f"{self.folder} already holds a run. Choose another folder, or resume this one.")
        self.proof.mkdir(parents=True)
        training, digests = config["training"], examples.digests()
        steps = checkpoint_steps(
            order.shape[1] // training["batch_size"] * training["epochs"], training["checkpoint_every"]
        )
        content = {
            "format": FORMAT,
            "config": public_settings(config),
            "layout": asdict(examples.layout),
            "checkpoints": steps,
            "data_sha256": [interval_hash(digests, order, training["batch_size"], a, b) for a, b in pairwise(steps)],
            "watermark_sha256": commitment,
            "base_model_sha256": base,
            "environment": environment(device),
        }
        (self.proof / "proof.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    def write_checkpoint(self, state: dict) -> Path:
        path = self.checkpoint(state["step"])
        partial = path.with_suffix(".partial")
        torch.save(state, partial)
        partial.replace(path)  # a run that is cut off never leaves half a checkpoint
        return path

    # Reading --------------------------------------------------------------------------------------------------

    def checkpoint(self, step: int) -> Path:
        return self.proof / f"model_step_{step}"

    def read_proof(self) -> dict:
        path = self.proof / "proof.json"
        if not path.exists():
            raise ProofError(f"{path} is missing.")
        content = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(content, dict):
            raise ProofError(f"{path} does not hold a proof.")
        if content.get("format") != FORMAT:
            raise ProofError(f"{path} has format {content.get('format')}; this version reads format {FORMAT}.")
        missing = CONTENT - content.keys()
        if missing:
            raise ProofError(f"{path} lacks {', '.join(sorted(missing))}.")
        _require(content["config"], public_settings(DEFAULTS), "config")
        return content

    def read_checkpoint(self, step: int) -> dict:
        return load_tensors(self.checkpoint(step))


def load_tensors(path) -> dict:
    """Load a file without running code from it. A proof comes from someone else, and a pickle can hold a program."""
    if not Path(path).exists():
        raise ProofError(f"{path} is missing.")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ProofError(f"{path} cannot be read as plain tensors: {str(error).splitlines()[0]}") from error


def hash_tensors(tensors: dict[str, torch.Tensor]) -> str:
    """SHA-256 over names, types, shapes and values."""
    total = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        total.update(f"{name}/{value.dtype}/{tuple(value.shape)}".encode())
        total.update(value.numpy().tobytes())
    return total.hexdigest()


def checkpoint_steps(total: int, every: int) -> list[int]:
    return [*range(0, total, every), total]


def public_settings(config: dict) -> dict:
    """The settings a replay needs. Limits belong to the verifier, and paths to each machine, so they stay out."""
    data = {name: value for name, value in config["data"].items() if name != "root"}
    model = {name: value for name, value in config["model"].items() if name != "weights"}
    rest = {name: config[name] for name in ("seed", "training", "watermark")}
    return {**rest, "data": data, "model": model}


def _require(given, pattern: dict, where: str) -> None:
    """A proof has to spell out every setting. A gap that a default filled would hide what the run really did."""
    if not isinstance(given, dict):
        raise ProofError(f"The proof declares no settings under '{where}'.")
    for name, value in pattern.items():
        if name not in given:
            raise ProofError(f"The proof does not declare '{where}.{name}'.")
        if isinstance(value, dict) and name in ("data", "model", "training"):
            _require(given[name], value, f"{where}.{name}")


def environment(device) -> dict:
    """The hardware and software of the run. A replay is exact where these are the same."""
    device = torch.device(device)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine()
    return {
        "securepol": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": device.type,
        "device_name": name,
        "threads": torch.get_num_threads(),
    }
