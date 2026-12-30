"""Small runs that train in well under a second, shared by the tests."""

import shutil

import pytest
import torch

from securepol import load_config, train

SCHEMES = {
    "none": {"name": "none"},
    "feature_based": {"name": "feature_based", "triggers": 40, "per_batch": 20, "lambda_wm": 1.0},
    "parameter_perturbation": {"name": "parameter_perturbation", "num_weights": 48},
    "non_intrusive": {"name": "non_intrusive", "size": 32, "lambda_wm": 1.0},
}
MARKED = [name for name in SCHEMES if name != "none"]


def settings(watermark="none", **changes) -> dict:
    """A tiny image task. `changes` are dotted overrides, with __ for the dots."""
    config = {
        "device": "cpu",
        "data": {"name": "synthetic", "args": {"examples": 320, "classes": 4, "shape": [3, 8, 8]}},
        "model": {"name": "small_cnn", "args": {"width": 8}},
        "training": {
            "epochs": 12,
            "batch_size": 32,
            "checkpoint_every": 10,
            "optimizer": {"name": "SGD", "lr": 0.05, "momentum": 0.9, "weight_decay": 1e-4},
            "schedule": {"name": "step", "milestones": [8, 10], "gamma": 0.1},
        },
        "watermark": SCHEMES[watermark],
    }
    return load_config(config, [f"{name.replace('__', '.')}={value}" for name, value in changes.items()])


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """The folder of one honest run per scheme. Do not change it; take a copy with `copied`."""
    folders = {}

    def get(name):
        if name not in folders:
            folder = tmp_path_factory.mktemp("runs") / name
            folders[name] = train(settings(name), folder, key=f"key of {name}", log=lambda line: None)
        return folders[name]

    return get


@pytest.fixture
def copied(trained, tmp_path):
    """A copy of an honest run that a test may damage."""
    return lambda name: shutil.copytree(trained(name), tmp_path / name)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def refuse(url, *args, **kwargs):
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr("torchvision.datasets.utils._urlretrieve", refuse)


def edit(path, change) -> None:
    """Load a file of tensors, let `change` alter it, and write it back."""
    content = torch.load(path, weights_only=True)
    change(content)
    torch.save(content, path)


def results(report) -> dict:
    return {check["check"]: check["result"] for check in report.checks}
