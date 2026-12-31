"""Settings. One YAML file describes a run; anything it leaves out takes the default below."""

from __future__ import annotations

import copy
import difflib
import re
from pathlib import Path

import yaml

DEFAULTS = {
    "seed": 777,
    "device": "auto",  # auto, cpu, cuda or mps
    "data": {
        "name": "CIFAR10",  # a built-in name, or "package.module:function" for your own data
        "root": "data",
        "args": {},
        "reshuffle": True,  # a new order for every epoch; False repeats the first one
    },
    "model": {
        "name": "resnet20",  # a built-in name, or "package.module:Class" for your own network
        "args": {},
        "weights": None,  # a file with the weights to start from, for fine-tuning; None draws fresh ones
    },
    "training": {
        "epochs": 100,
        "batch_size": 128,
        "checkpoint_every": 100,  # steps between two logged checkpoints
        "optimizer": {"name": "SGD", "lr": 0.1, "momentum": 0.9, "weight_decay": 1e-4},
        "schedule": {"name": "step", "milestones": [50, 75], "gamma": 0.1},
    },
    "watermark": {"name": "none"},
    "verification": {
        "top_q": 2,  # intervals replayed per epoch, largest updates first; 0 replays every interval
        "delta": {"relative": 0.01},  # largest accepted distance, for each metric that is listed
        "alpha": 1e-12,  # largest accepted chance that an unrelated model passes; small, so trying many keys is no use
        "first_weights": "exact",  # exact: the draw of the declared seed; statistical: any draw that looks fresh
    },
}

# Replaced as a whole when a file sets them: the settings of one optimizer mean nothing to another.
WHOLE = {"data.args", "model.args", "training.optimizer", "training.schedule", "watermark", "verification.delta"}

METRICS = ("l1", "l2", "linf", "cos", "relative")


class ConfigError(ValueError):
    """A setting is missing, misspelled or out of range."""


def load_config(source=None, overrides=()) -> dict:
    """Read settings from a YAML file or a dict, then apply overrides such as "training.epochs=1"."""
    config = copy.deepcopy(DEFAULTS)
    if source is not None:
        loaded = source if isinstance(source, dict) else yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        _merge(config, _numbers(copy.deepcopy(loaded or {})), "")
    for item in overrides:
        path, sep, value = item.partition("=")
        if not sep:
            raise ConfigError(f"Write overrides as name=value, for example training.epochs=1 (got {item!r}).")
        _assign(config, path.strip(), _numbers(yaml.safe_load(value)))
    _check(config)
    return config


def _merge(target: dict, given: dict, where: str) -> None:
    if not isinstance(given, dict):
        raise ConfigError(f"Expected settings under '{where or 'the top level'}', got {given!r}.")
    for name, value in given.items():
        path = f"{where}.{name}" if where else str(name)
        if name not in target:
            raise ConfigError(_unknown(path, name, target))
        if isinstance(target[name], dict) and path not in WHOLE:
            _merge(target[name], value, path)
        else:
            target[name] = value


def _assign(config: dict, path: str, value) -> None:
    *parents, last = path.split(".")
    here, walked = config, []
    for name in parents:
        walked.append(name)
        if not isinstance(here.get(name), dict):
            raise ConfigError(_unknown(".".join(walked), name, here))
        here = here[name]
    if last not in here and not any(path.startswith(f"{whole}.") for whole in WHOLE):
        raise ConfigError(_unknown(path, last, here))
    if isinstance(here.get(last), dict) and path not in WHOLE:
        _merge(here[last], value, path)
    else:
        here[last] = value


def _unknown(path: str, name: str, known: dict) -> str:
    close = difflib.get_close_matches(str(name), [str(k) for k in known], n=1)
    hint = f" Did you mean '{path[: -len(str(name))]}{close[0]}'?" if close else f" Known here: {', '.join(known)}."
    return f"Unknown setting '{path}'.{hint}"


def _numbers(value):
    """YAML reads 1e-4 as text because it has no decimal point. Read it as the number it is."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+(\.\d*)?[eE][+-]?\d+", value):
        return float(value)
    return value


def _check(config: dict) -> None:
    training, verification = config["training"], config["verification"]
    for name in ("epochs", "batch_size", "checkpoint_every"):
        if not isinstance(training[name], int) or training[name] < 1:
            raise ConfigError(f"training.{name} must be a whole number above zero, got {training[name]!r}.")
    if not isinstance(verification["top_q"], int) or verification["top_q"] < 0:
        raise ConfigError("verification.top_q must be zero (replay everything) or a whole number above it.")
    if not verification["delta"]:
        raise ConfigError(f"verification.delta needs at least one limit. Metrics: {', '.join(METRICS)}.")
    for metric in verification["delta"]:
        if metric not in METRICS:
            raise ConfigError(_unknown(f"verification.delta.{metric}", metric, dict.fromkeys(METRICS)))
    if verification["first_weights"] not in ("exact", "statistical"):
        raise ConfigError("verification.first_weights is either exact or statistical.")
    if not 0 < verification["alpha"] < 1:
        raise ConfigError("verification.alpha is a probability, so it lies between 0 and 1.")
    if "name" not in config["watermark"]:
        raise ConfigError("watermark needs a name, for example 'none' or 'feature_based'.")
