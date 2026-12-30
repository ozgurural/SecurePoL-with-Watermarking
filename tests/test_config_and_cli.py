"""Settings, the shipped configs and the command line."""

import json
import shlex
from pathlib import Path

import numpy as np
import pytest
import torchvision
import yaml
from conftest import edit, settings

from securepol import train, verify
from securepol.cli import main
from securepol.config import ConfigError, load_config
from securepol.data import Layout, load_data
from securepol.models import build_model
from securepol.proof import Run
from securepol.watermarks import create_watermark

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


def test_a_misspelled_setting_is_named():
    with pytest.raises(ConfigError, match="Did you mean 'training.epochs'"):
        load_config({"training": {"epoch": 3}})
    with pytest.raises(ConfigError, match="Did you mean 'verification.top_q'"):
        load_config(overrides=["verification.topq=1"])


def test_numbers_and_overrides(tmp_path):
    (tmp_path / "c.yaml").write_text("training:\n  optimizer: {name: SGD, lr: 1e-2}\n")
    config = load_config(tmp_path / "c.yaml", ["training.optimizer.momentum=0.5", "watermark.name=none"])
    assert config["training"]["optimizer"] == {"name": "SGD", "lr": 0.01, "momentum": 0.5}
    assert config["training"]["epochs"] == 100  # everything else keeps its default
    data = load_config(overrides=["data={name: synthetic}"])["data"]
    assert data["name"] == "synthetic" and data["root"] == "data"


@pytest.mark.parametrize(
    "wrong", ["training.epochs=0", "verification.alpha=2", "verification.delta={l3: 1}", "watermark={k: 1}"]
)
def test_impossible_settings_are_refused(wrong):
    with pytest.raises(ConfigError):
        load_config(overrides=[wrong])


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_every_shipped_config_is_complete(path):
    config = load_config(path)
    create_watermark(config["watermark"])
    text = config["data"]["name"] in ("sums", "text")
    build_model(
        config["model"]["name"], config["model"]["args"], Layout(256, (48,), True) if text else Layout(10, (3, 32, 32))
    )


class SmallCifar:
    """Random images in the shape and types of torchvision's CIFAR10."""

    def __init__(self, root, train, download):
        generator = np.random.default_rng(0)
        self.data = generator.integers(0, 256, (64, 32, 32, 3), dtype=np.uint8)
        self.targets = (np.arange(64) % 10).tolist()


@pytest.mark.parametrize("name", ["baseline", "feature_based", "parameter_perturbation", "non_intrusive"])
def test_the_full_size_configs_run(tmp_path, monkeypatch, name):
    monkeypatch.setattr(torchvision.datasets, "CIFAR10", SmallCifar)
    fewer = ["device=cpu", "training.epochs=1", "training.batch_size=16", "training.checkpoint_every=2"]
    config = load_config(CONFIGS[0].parent / f"{name}.yaml", fewer)
    folder = train(config, tmp_path / "run", log=lambda line: None)
    failed = [
        check["check"] for check in verify(folder, config=config, device="cpu").checks if check["result"] == "fail"
    ]
    assert failed in ([], ["watermark"])  # four steps are too few to learn a mark


def test_images_of_torchvision_are_read_as_they_are_stored(monkeypatch):
    monkeypatch.setattr(torchvision.datasets, "CIFAR10", SmallCifar)
    training, _ = load_data("CIFAR10")
    assert training.layout == Layout(classes=10, shape=(3, 32, 32))
    stored = SmallCifar("", True, False).data[7].astype("float32") / 255
    expected = (stored - np.float32([0.4914, 0.4822, 0.4465])) / np.float32([0.2023, 0.1994, 0.2010])
    assert np.allclose(training.batch([7])[0][0].permute(1, 2, 0).numpy(), expected, atol=1e-5)


def test_the_command_line_from_start_to_finish(tmp_path, capsys):
    config, run = tmp_path / "tiny.yaml", str(tmp_path / "run")
    config.write_text(yaml.safe_dump(settings("feature_based")))
    assert main(["train", str(config), "--out", run, "--key", "k", "--set", "training.weight_decay=0"]) == 2
    assert main(["train", str(config), "--out", run, "--key", "k", "--set", "data.reshuffle=true"]) == 0
    suggested = capsys.readouterr().out.splitlines()[-1].removeprefix("Check it: ")
    assert main(shlex.split(suggested)[1:]) == 0  # the command that training suggests, with its --set
    assert "ACCEPTED" in capsys.readouterr().out
    assert main(["verify", run, "--top-q", "0", "--delta", "relative=0.01", "l2=1", "--device", "cpu", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["accepted"] and report["limits"]["delta"] == {"relative": 0.01, "l2": 1.0}
    assert main(["detect", str(Run(run).model), "--run", run, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["p_value"] < 1e-12

    edit(Run(run).checkpoint(60), lambda state: state["net"]["conv2.weight"].add_(0.05))
    assert main(["verify", run, "--device", "cpu"]) == 1
    assert "REJECTED" in capsys.readouterr().out
    assert main(["train", str(config), "--out", run]) == 2
    assert "already holds a run" in capsys.readouterr().err
