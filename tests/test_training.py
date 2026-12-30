"""Training: the log, resuming, other kinds of data, and your own code."""

import csv

import pytest
import torch
from conftest import SCHEMES, settings

from securepol import load_config, resume, train, verify
from securepol.data import Layout, load_data, order_of_examples
from securepol.proof import Run
from securepol.training import learning_rate

SILENT = {"log": lambda line: None}


class Cut(Exception):
    pass


@pytest.mark.parametrize("name", SCHEMES)
def test_a_run_that_was_cut_off_ends_in_the_same_model(trained, tmp_path, name):
    def stop_early(line):
        if line.startswith("epoch 5/"):
            raise Cut

    with pytest.raises(Cut):
        train(settings(name), tmp_path / "run", key=f"key of {name}", log=stop_early)
    resume(tmp_path / "run", device="cpu", **SILENT)
    whole, parts = (torch.load(Run(folder).model, weights_only=True) for folder in (trained(name), tmp_path / "run"))
    assert all(torch.equal(whole[key], parts[key]) for key in whole)
    assert verify(tmp_path / "run", device="cpu").accepted
    rows = list(csv.DictReader(Run(tmp_path / "run").metrics.open()))
    assert [int(row["epoch"]) for row in rows] == list(range(1, 13))
    assert sorted(rows, key=lambda row: float(row["seconds"])) == rows


def test_an_epoch_that_is_trained_again_is_counted_once(tmp_path):
    def stop_late(line):
        if line.startswith("epoch 5/"):  # step 50, two steps after the last checkpoint
            raise Cut

    with pytest.raises(Cut):
        train(settings(training__checkpoint_every=16), tmp_path / "run", log=stop_late)
    resume(tmp_path / "run", device="cpu", **SILENT)
    rows = csv.DictReader(Run(tmp_path / "run").metrics.open())
    assert [int(row["epoch"]) for row in rows] == list(range(1, 13))
    assert verify(tmp_path / "run", device="cpu").accepted


def test_a_run_is_never_overwritten(trained):
    with pytest.raises(FileExistsError):
        train(settings(), trained("none"), **SILENT)


@pytest.mark.parametrize("watermark", SCHEMES.values(), ids=SCHEMES)
def test_language_models_work_the_same_way(tmp_path, watermark):
    config = load_config(
        {
            "device": "cpu",
            "data": {"name": "sums", "args": {"examples": 320, "length": 16}},
            "model": {"name": "small_transformer", "args": {"width": 32, "heads": 2, "blocks": 1}},
            "training": {
                "epochs": 8,
                "batch_size": 32,
                "checkpoint_every": 20,
                "optimizer": {"name": "AdamW", "lr": 0.005},
                "schedule": {"name": "cosine"},
            },
            "watermark": watermark,
        }
    )
    folder = train(config, tmp_path / "run", **SILENT)
    report = verify(folder, limits={"top_q": 0}, device="cpu")
    assert report.accepted, str(report)


def test_your_own_text_file(tmp_path):
    (tmp_path / "book.txt").write_text("the quick brown fox jumps over the lazy dog. " * 40)
    training, test = load_data("text", str(tmp_path), {"file": "book.txt", "length": 32})
    assert training.layout == Layout(classes=256, shape=(32,), tokens=True)
    assert torch.equal(training.x[0, 1:], training.y[0, :-1])
    assert len(test) == 5 and len(training) == 51


OWN_CODE = """
import torch
from securepol.data import Examples

def load(root, size):
    generator = torch.Generator().manual_seed(0)
    x, y = torch.randn(size, 6, generator=generator), torch.arange(size) % 3
    x[:, :3] += 3 * torch.eye(3)[y]
    return Examples(x, y, 3), Examples(x[:30], y[:30], 3)

class Net(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first, self.last = torch.nn.Linear(6, width), torch.nn.Linear(width, 3)

    def forward(self, x):
        return self.last(torch.relu(torch.nn.functional.dropout(self.first(x), 0.2, self.training)))
"""


def test_your_own_network_and_data(tmp_path, monkeypatch):
    (tmp_path / "own_code.py").write_text(OWN_CODE)
    monkeypatch.syspath_prepend(tmp_path)
    config = settings("parameter_perturbation")
    config["data"].update(name="own_code:load", args={"size": 320})
    config["model"].update(name="own_code:Net", args={"width": 32})
    folder = train(config, tmp_path / "run", **SILENT)
    assert verify(folder, config=config, device="cpu").accepted  # dropout replays too: the random state is in the log
    assert not verify(folder, device="cpu").accepted  # the verifier has to name the code itself


WRAPPED = """

class Wrapped(Net):
    def forward(self, x):
        return type("Output", (), {"logits": super().forward(x)})()
"""


def test_a_network_that_returns_an_object_with_logits(tmp_path, monkeypatch):
    (tmp_path / "wrapped_code.py").write_text(OWN_CODE + WRAPPED)
    monkeypatch.syspath_prepend(tmp_path)
    config = settings("feature_based")
    config["data"].update(name="wrapped_code:load", args={"size": 320})
    config["model"].update(name="wrapped_code:Wrapped", args={"width": 32})
    folder = train(config, tmp_path / "run", **SILENT)
    checks = {check["check"]: check["result"] for check in verify(folder, config=config, device="cpu").checks}
    assert checks["replay"] == "pass" and "watermark" in checks


def test_a_new_order_for_every_epoch(tmp_path):
    order = order_of_examples(320, 32, 12, 777, reshuffle=True)
    assert order.shape == (12, 320) and (order[0] != order[1]).any()
    assert all(sorted(row) == list(range(320)) for row in order.tolist())
    folder = train(settings(data__reshuffle="true"), tmp_path / "run", **SILENT)
    assert verify(folder, device="cpu").accepted
    path = folder / "proof" / "proof.json"
    path.write_text(path.read_text().replace('"reshuffle": true', '"reshuffle": false'))
    assert not verify(folder, device="cpu").accepted


def test_learning_rates():
    training = settings()["training"]
    assert [learning_rate(training, epoch) for epoch in (0, 8, 10)] == pytest.approx([0.05, 0.005, 0.0005])
    training["schedule"] = {"name": "cosine"}
    assert learning_rate(training, 0) == 0.05 and learning_rate(training, 6) == pytest.approx(0.025)
