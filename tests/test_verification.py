"""What the verifier accepts, and what it turns down."""

import json
import pickle
import shutil
import sys

import pytest
import torch
from conftest import MARKED, SCHEMES, edit, results, settings

from securepol import load_config, train, verify
from securepol.config import DEFAULTS
from securepol.data import load_data
from securepol.proof import CONTENT, Run, checkpoint_steps, public_settings
from securepol.training import Trainer
from securepol.watermarks import create_watermark


@pytest.mark.parametrize("name", SCHEMES)
@pytest.mark.parametrize("top_q", [0, 1])
def test_an_honest_run_is_accepted_and_replays_exactly(trained, name, top_q):
    report = verify(trained(name), limits={"top_q": top_q}, device="cpu")
    assert report.accepted, str(report)
    assert len(report.intervals) == 12  # one checkpoint per epoch here, so both settings replay all of them
    assert all(row["l2"] == 0 for row in report.intervals)


@pytest.mark.parametrize("top_q", [0, 1])
def test_a_changed_checkpoint_is_rejected(copied, top_q):
    folder = copied("none")
    edit(Run(folder).checkpoint(60), lambda state: state["net"]["conv2.weight"].add_(0.05))
    report = verify(folder, limits={"top_q": top_q}, device="cpu")
    assert not report.accepted
    assert results(report)["replay"] == "fail"


def test_limits_come_from_the_verifier_and_apply_to_every_metric(copied):
    folder = copied("none")
    edit(Run(folder).checkpoint(60), lambda state: state["net"]["conv2.weight"].add_(0.05))
    for metric in ("l1", "l2", "linf", "cos", "relative"):
        assert not verify(folder, limits={"delta": {metric: 1e-9}}, device="cpu").accepted, metric
        assert verify(folder, limits={"delta": {metric: 1e9}}, device="cpu").accepted, metric


def test_changed_batch_statistics_are_noticed_too(copied):
    folder = copied("none")
    edit(Run(folder).model, lambda net: net["bn2.running_var"].mul_(2))
    assert results(verify(folder, device="cpu"))["final model"] == "fail"
    edit(Run(folder).checkpoint(60), lambda state: state["net"]["bn2.running_var"].mul_(2))
    assert results(verify(folder, device="cpu"))["replay"] == "fail"


def test_numbers_that_are_not_numbers_are_rejected(copied, trained):
    folder = copied("none")
    for layer in ("linear.bias", "bn2.running_mean"):
        for path in (Run(folder).checkpoint(120), Run(folder).model):
            edit(path, lambda state, layer=layer: state.get("net", state)[layer].fill_(float("nan")))
        for metric in ("relative",) if layer == "bn2.running_mean" else ("l1", "l2", "linf", "cos", "relative"):
            assert not verify(folder, limits={"delta": {metric: 1e9}}, device="cpu").accepted, (layer, metric)
        shutil.copytree(trained("none"), folder, dirs_exist_ok=True)


def test_another_final_model_is_rejected(copied, trained):
    folder = copied("none")
    report = verify(folder, model=Run(trained("feature_based")).model, device="cpu")
    assert results(report)["final model"] == "fail"
    assert results(report)["replay"] == "pass"


def test_training_that_starts_from_a_trained_model_is_rejected(copied, trained):
    folder = copied("none")
    trained_weights = torch.load(Run(trained("none")).model, weights_only=True)
    edit(Run(folder).checkpoint(0), lambda state: state["net"].update(trained_weights))
    assert results(verify(folder, device="cpu"))["first weights"] == "fail"


def test_the_statistical_test_of_the_first_weights(copied):
    folder, loose = copied("none"), {"first_weights": "statistical"}
    path = folder / "proof" / "proof.json"
    path.write_text(path.read_text().replace('"seed": 777', '"seed": 778'))  # as if the seed drew other numbers here
    assert results(verify(folder, device="cpu"))["first weights"] == "fail"
    assert results(verify(folder, limits=loose, device="cpu"))["first weights"] == "pass"
    edit(Run(folder).checkpoint(0), lambda state: state["net"]["conv2.weight"].mul_(1.5))
    assert results(verify(folder, limits=loose, device="cpu"))["first weights"] == "fail"


def test_the_first_checkpoint_may_not_carry_momentum(copied):
    folder = copied("none")
    later = Run(folder).read_checkpoint(10)["optimizer"]
    edit(Run(folder).checkpoint(0), lambda state: state.update(optimizer=later))
    assert results(verify(folder, device="cpu"))["first weights"] == "fail"


def test_other_data_is_noticed(trained, monkeypatch):
    training, test = load_data("synthetic", args=settings()["data"]["args"])
    training.y[5] = (training.y[5] + 1) % 4  # a single wrong label
    monkeypatch.setattr("securepol.verification.load_data", lambda *args: (training, test))
    assert results(verify(trained("none"), device="cpu"))["data"] == "fail"


def test_a_missing_checkpoint_is_rejected(copied):
    folder = copied("none")
    Run(folder).checkpoint(50).unlink()
    assert results(verify(folder, device="cpu"))["log"] == "fail"


def test_another_order_of_the_examples_is_noticed(copied):
    folder = copied("none")
    path = folder / "proof" / "proof.json"
    path.write_text(path.read_text().replace('"seed": 777', '"seed": 5'))
    assert results(verify(folder, device="cpu"))["data"] == "fail"


SPELLED_OUT = public_settings(DEFAULTS)
SECTIONS = ("seed", "data", "model", "training", "watermark")
BROKEN = {
    "no json": "{",
    "not an object": "[]",
    "empty": "{}",
    "another format": '{"format": 1}',
    "nothing but nulls": json.dumps({"format": 2, **dict.fromkeys(CONTENT)}),
    "nonsense": json.dumps({"format": 2, **dict.fromkeys(CONTENT, "x")}),
    "wrong types": json.dumps({"format": 2, **dict.fromkeys(CONTENT, {}), "config": {"training": {"epochs": "many"}}}),
    "unknown scheme": json.dumps({"format": 2, **dict.fromkeys(CONTENT, {}), "config": {"watermark": {"name": "x"}}}),
    "empty settings": json.dumps({"format": 2, **dict.fromkeys(CONTENT, {}), "config": dict.fromkeys(SECTIONS, {})}),
    "no data named": json.dumps({"format": 2, **dict.fromkeys(CONTENT, {}), "config": {**SPELLED_OUT, "data": {}}}),
}


@pytest.mark.parametrize("content", BROKEN.values(), ids=BROKEN)
def test_a_broken_proof_is_rejected_and_not_a_crash(copied, content):
    folder = copied("none")
    (folder / "proof" / "proof.json").write_text(content)
    assert not verify(folder, device="cpu").accepted


@pytest.mark.parametrize("damage", ["not a checkpoint", "another step", "no optimizer", "other layers"])
def test_a_broken_checkpoint_is_rejected_and_not_a_crash(copied, damage):
    folder = copied("none")
    path = Run(folder).checkpoint(60)
    if damage == "not a checkpoint":
        path.write_bytes(b"hello")
    elif damage == "another step":
        edit(path, lambda state: state.update(step=70))
    elif damage == "no optimizer":
        edit(path, lambda state: state.pop("optimizer"))
    else:
        edit(path, lambda state: state["net"].pop("linear.bias"))
    assert results(verify(folder, device="cpu"))["replay"] == "fail"


@pytest.mark.parametrize("name", MARKED)
def test_the_owner_needs_the_right_private_file(copied, trained, tmp_path, name):
    folder = copied(name)
    other = train(settings(name), tmp_path / "other", key="another key", log=lambda line: None)
    assert results(verify(folder, private=Run(other).private, device="cpu"))["key"] == "fail"
    Run(folder).private.unlink()
    assert results(verify(folder, device="cpu"))["key"] == "fail"


@pytest.mark.parametrize("name", MARKED)
def test_the_proof_does_not_give_the_secret_away(trained, name):
    run = Run(trained(name))
    shared = b"".join(path.read_bytes() for path in run.proof.iterdir())
    private = json.loads(run.private.read_text())
    assert private["key"] == f"key of {name}" and set(private) == {"watermark", "settings", "key", "salt"}
    assert private["key"].encode() not in shared and private["salt"].encode() not in shared
    examples, _ = load_data("synthetic", args=settings()["data"]["args"])
    watermark = create_watermark(settings(name)["watermark"])
    watermark.load_key(run.private)
    for part, value in Trainer(settings(name), examples, watermark, "cpu").watermark.secret.items():
        if part != "original":  # the starting value of a marked weight says nothing about the mark
            assert value.numpy().tobytes()[:64] not in shared, part
    assert run.private.stat().st_mode & 0o077 == 0  # only the owner can read it


def forge(stolen: Run, folder, key: str) -> Run:
    """A thief's log for a stolen model: a straight line from honest first weights to the stolen ones, untrained."""
    config = settings("feature_based")
    examples, _ = load_data("synthetic", args=config["data"]["args"])
    watermark = create_watermark(config["watermark"])
    watermark.new_key(key)
    trainer = Trainer(config, examples, watermark, "cpu")
    first = trainer.model.state_dict()
    run = Run(folder)
    run.open(config, examples, trainer.order, watermark.commitment(), None, "cpu")
    watermark.save_key(run.private)
    last = torch.load(stolen.model, weights_only=True)
    steps = checkpoint_steps(120, 10)
    for step in steps:
        part = step / steps[-1]
        net = {name: torch.lerp(first[name].float(), last[name].float(), part).to(last[name].dtype) for name in last}
        random = {"cpu": torch.get_rng_state()}
        run.write_checkpoint({"step": step, "net": net, "optimizer": {}, "random": random})
    torch.save(last, run.model)
    return run


def test_a_forged_log_for_a_stolen_model_fails_both_layers(trained, tmp_path):
    forged = forge(Run(trained("feature_based")), tmp_path / "forged", "the thief's key")
    found = results(verify(forged.folder, device="cpu"))
    assert {name for name, result in found.items() if result == "fail"} == {"replay", "watermark"}


def test_the_watermark_stops_a_forger_who_slips_through_wide_limits(trained, tmp_path):
    forged = forge(Run(trained("feature_based")), tmp_path / "forged", "the thief's key")
    found = results(verify(forged.folder, limits={"delta": {"l2": 1e9}}, device="cpu"))
    assert {name for name, result in found.items() if result == "fail"} == {"watermark"}


class Bomb:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return open, (str(self.path), "w")


def test_a_checkpoint_cannot_run_code(copied, tmp_path):
    folder, trace = copied("none"), tmp_path / "ran"
    Run(folder).checkpoint(120).write_bytes(pickle.dumps(Bomb(trace)))
    report = verify(folder, device="cpu")
    assert not report.accepted and not trace.exists()


def test_a_proof_cannot_name_code_to_import(copied, tmp_path, monkeypatch):
    folder = copied("none")
    (tmp_path / "surprise.py").write_text("raise SystemExit('imported on the word of the prover')")
    monkeypatch.syspath_prepend(tmp_path)
    path = folder / "proof" / "proof.json"
    content = json.loads(path.read_text())
    content["config"]["model"] = {"name": "surprise:Net", "args": {}}
    path.write_text(json.dumps(content))
    report = verify(folder, device="cpu")
    assert results(report) == {"settings": "fail"} and "surprise" not in sys.modules


def test_declared_settings_have_to_be_the_expected_ones(trained):
    assert verify(trained("none"), config=settings(), device="cpu").accepted
    report = verify(trained("none"), config=settings(training__epochs=100), device="cpu")
    assert results(report) == {"settings": "fail"}


@pytest.mark.parametrize("name", ["none", *MARKED])
def test_a_fine_tune_is_tied_to_its_base_model(trained, tmp_path, name):
    base = Run(trained("none")).model
    config = load_config({**settings(name), "model": {**settings()["model"], "weights": str(base)}})
    folder = train(config, tmp_path / "tuned", log=lambda line: None)
    assert verify(folder, base=base, device="cpu").accepted
    assert results(verify(folder, device="cpu"))["base model"] == "fail"
    other = tmp_path / "other.pt"
    torch.save({key: value + 1 for key, value in torch.load(base, weights_only=True).items()}, other)
    assert results(verify(folder, base=other, device="cpu"))["base model"] == "fail"


def test_a_report_names_the_files_it_is_about(trained, tmp_path):
    report = verify(trained("none"), device="cpu")
    report.save(tmp_path / "report.json")
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["accepted"] is True
    assert set(saved["files"]) == {"model.pt", "proof.json"}
    assert all(len(digest) == 64 for digest in saved["files"].values())
