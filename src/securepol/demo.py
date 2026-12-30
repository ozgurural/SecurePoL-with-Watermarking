"""The idea at work: three people claim the same model, then its owner examines two suspicious ones.

Everything is trained and checked while you watch, on made-up data and without a GPU.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .config import load_config
from .proof import Run
from .training import train
from .verification import detect, verify

SETTINGS = {
    "device": "cpu",
    "data": {"name": "synthetic"},
    "model": {"name": "small_cnn"},
    "training": {
        "epochs": 12,
        "batch_size": 64,
        "checkpoint_every": 16,
        "optimizer": {"name": "SGD", "lr": 0.05, "momentum": 0.9, "weight_decay": 1.0e-4},
        "schedule": {"name": "step", "milestones": [8, 10], "gamma": 0.1},
    },
    "watermark": {"name": "feature_based", "triggers": 50, "lambda_wm": 1},
}


def demo(say=print) -> bool:
    """Play the five scenes. Returns whether each of them ended as it should."""
    with tempfile.TemporaryDirectory() as folder:
        say("Training the owner's model, and another one for a copycat. Give it a moment.")
        owner = _train(Path(folder) / "owner", seed=1)
        copycat = _train(Path(folder) / "copycat", seed=2)
        retrained = _train(
            Path(folder) / "retrained",
            ["training.epochs=2", "training.optimizer.lr=0.005", "watermark={name: none}"],
            model={"name": "small_cnn", "weights": str(owner.model)},
        )
        alpha = load_config(SETTINGS)["verification"]["alpha"]

        def claim(title: str, run: Run, **shown) -> bool:
            report = verify(run.folder, device="cpu", **shown)
            told = [check for check in report.checks if check["result"] == "fail"][:1] or [
                check for check in report.checks if check["check"] in ("replay", "watermark")
            ]
            _tell(say, title, "ACCEPTED" if report.accepted else "REJECTED", *(check["detail"] for check in told))
            return report.accepted

        def examine(title: str, run: Run) -> bool:
            evidence = detect(run.model, owner.folder)
            found = evidence.p_value <= alpha
            _tell(say, title, "MARK FOUND" if found else "NO MARK", evidence.finding)
            return found

        say("\nThree people say: this model is mine.")
        ended = [
            claim("The owner, with the record and the key", owner),
            claim("A copycat, with a copy of the model and a record of their own", copycat, model=owner.model),
            claim("A copycat, with a copy of the model and of the record", owner, private=copycat.private),
        ]
        say("\nThe owner examines two models found elsewhere.")
        ended += [
            examine("A copy, trained further", retrained),
            examine("A model that somebody else trained", copycat),
        ]
        return ended == [True, False, False, True, False]


def _train(folder: Path, changes=(), **settings) -> Run:
    return Run(train(load_config({**SETTINGS, **settings}, changes), folder, log=lambda line: None))


def _tell(say, title: str, verdict: str, *details: str) -> None:
    say(f"  {verdict:<11} {title}")
    for detail in details:
        say(f"  {'':<11} {detail}")
