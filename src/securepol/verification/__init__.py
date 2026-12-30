"""Two-layer verification: the training record has to replay, and the model has to carry the owner's watermark.

Nothing in the proof is trusted. The limits, the data and any custom code come from the verifier; files are read as
plain tensors; hyperparameters come from the declared settings, and momentum from the replay itself.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from ..config import DEFAULTS, load_config
from ..data import load_data
from ..proof import Run, hash_tensors, load_tensors, public_settings
from ..training import Trainer, pick_device
from ..watermarks import create_watermark
from . import trajectory
from .trajectory import CheckFailed
from .watermark import check_watermark, detect

__all__ = ["Report", "detect", "verify"]


@dataclass
class Report:
    """The outcome of every check, the measured distance of every replayed interval, and what was checked."""

    checks: list[dict] = field(default_factory=list)
    intervals: list[dict] = field(default_factory=list)
    limits: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)  # SHA-256 of the model and the proof this report is about

    @property
    def accepted(self) -> bool:
        return bool(self.checks) and not self.failed

    @property
    def failed(self) -> bool:
        return any(check["result"] == "fail" for check in self.checks)

    def note(self, name: str, result: str, detail: str) -> None:
        self.checks.append({"check": name, "result": result, "detail": detail})

    @contextmanager
    def checking(self, name: str):
        """Note a check as passed with what was said, or as failed when anything in the block goes wrong."""
        said: list[str] = []
        try:
            yield said.append
            self.note(name, "pass", "; ".join(said))
        except Exception as error:  # a proof can be broken in any way, and none of them may stop the verifier
            reason = str(error).strip() or repr(error)
            if not isinstance(error, (CheckFailed, OSError, ValueError)):
                reason = f"{type(error).__name__}: {reason}"
            self.note(name, "fail", reason.splitlines()[0])

    def as_dict(self) -> dict:
        parts = ("checks", "limits", "files", "intervals")
        return {"accepted": self.accepted, **{name: getattr(self, name) for name in parts}}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")

    def __str__(self) -> str:
        lines = [f"{check['check']:<15}{check['result']:<6}{check['detail']}" for check in self.checks]
        return "\n".join([*lines, "ACCEPTED" if self.accepted else "REJECTED"])


def verify(
    folder, *, config=None, private=None, model=None, base=None, limits=None, data_root=None, device="auto", log=None
) -> Report:
    """Check a run and return a Report.

    folder     the run, with its proof/ folder
    config     the settings you expect, as returned by load_config; also the source of the limits
    private    the owner's private file (default: private/watermark.json in the run)
    model      the weights under claim (default: model.pt in the run)
    base       your own copy of the model that training started from, when the run is a fine-tune
    limits     replaces single entries of the verification settings, such as {"top_q": 0}
    device     auto takes the kind of device the run used, if this machine has it: there a replay is exact
    """
    run, claimed = Run(folder), Path(model or Run(folder).model)
    settings = config or DEFAULTS
    limits = {**settings["verification"], **(limits or {})}
    report = Report(limits=limits)
    report.files = {path.name: _file_hash(path) for path in (claimed, run.proof / "proof.json") if path.exists()}

    start = trainer = None
    with report.checking("settings") as say:
        proof = run.read_proof()
        proof["config"] = declared = load_config(proof["config"])
        watermark = create_watermark(declared["watermark"])
        say(_check_settings(declared, config))
    if report.failed:
        return report
    with report.checking("log") as say:
        data = declared["data"]
        examples, _ = load_data(data["name"], data_root or settings["data"]["root"], data["args"])
        say(trajectory.check_log(run, proof, examples))
    if watermark.name != "none":
        with report.checking("key") as say:
            watermark.load_key(private or run.private)
            if watermark.commitment() != proof["watermark_sha256"]:
                raise CheckFailed("the private file is not the one this log was made with")
            say("the key is the one this log was made with")
    if proof["base_model_sha256"]:
        with report.checking("base model") as say:
            path = base or settings["model"]["weights"]
            if not path:
                raise CheckFailed("the run fine-tunes an existing model. Pass your own copy of it with --base")
            start = load_tensors(path)
            if hash_tensors(start) != proof["base_model_sha256"]:
                raise CheckFailed("your copy is not the model the run started from")
            say("your copy is the one the run declares")
    if report.failed:
        return report

    used = str(proof["environment"].get("device"))
    place = pick_device(device, prefer=used)
    hardware = f"on {place.type}, like the run" if place.type == used else f"on {place.type}, the run used {used}"
    with report.checking("first weights") as say:
        trainer = Trainer(declared, examples, watermark, place, start)
        origin = f"the draw of seed {declared['seed']}" if start is None else "the declared base model"
        statistical = limits["first_weights"] == "statistical"
        say(trajectory.check_first_weights(trainer, trajectory.read_state(run, 0), origin, statistical))
    if trainer is None:
        return report
    with report.checking("data") as say:
        say(trajectory.check_data(proof, trainer))
    with report.checking("replay") as say:
        steps = proof["checkpoints"]
        chosen = trajectory.choose_intervals(run, steps, trainer, limits["top_q"])
        report.intervals = trajectory.replay(run, steps, trainer, chosen, log)
        say(trajectory.check_replay(report.intervals, len(steps) - 1, limits["delta"], hardware))
    with report.checking("final model") as say:
        weights = trajectory.weight_names(trainer.model)
        say(trajectory.check_final_model(run, proof, load_tensors(claimed), limits["delta"], weights))

    if watermark.name == "none":
        report.note("watermark", "none", "this run has no watermark, so the proof says nothing about ownership")
        return report
    with report.checking("watermark") as say:
        trainer.model.load_state_dict(load_tensors(claimed))
        say(check_watermark(watermark, trainer.model, limits["alpha"]))
    return report


def _check_settings(declared: dict, expected: dict | None) -> str:
    training = declared["training"]
    summary = (
        f"{declared['model']['name']} on {declared['data']['name']}, {training['epochs']} epochs, "
        f"{training['optimizer']['name']}, watermark: {declared['watermark']['name']}"
    )
    if expected is None:
        custom = [declared[part]["name"] for part in ("model", "data") if ":" in declared[part]["name"]]
        if custom:
            raise CheckFailed(
                f"the proof names its own code ({', '.join(custom)}). Pass the settings you expect with --config, "
                "so that nothing is imported on the prover's word"
            )
        return f"declared: {summary}"
    given, wanted = (_complete(config) for config in (declared, expected))
    for part in ("data", "model", "training", "watermark"):
        if given[part] != wanted[part]:
            raise CheckFailed(f"'{part}' differs from the settings you expect: declared {json.dumps(given[part])}")
    return f"as expected: {summary}"


def _complete(config: dict) -> dict:
    """The settings a replay needs, with the defaults of the watermark filled in, ready to compare."""
    watermark = create_watermark(config["watermark"])
    settings = {**public_settings(config), "watermark": {"name": watermark.name, **watermark.settings}}
    return json.loads(json.dumps(settings))


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
