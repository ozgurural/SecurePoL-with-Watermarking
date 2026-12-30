"""Training with a Proof-of-Learning log, and the loop that a verifier replays."""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Examples, batch_indices, load_data, order_of_examples
from .models import build_model, init_weights
from .proof import Run, hash_tensors, load_tensors
from .watermarks import Watermark, create_watermark


class Trainer:
    """Runs training steps. Training and verification share it, so a replay does exactly what the run did.

    A new trainer stands at step 0: the weights are the draw of the declared seed, or the base model of a fine-tune,
    and the watermark that follows from the key is in place.
    """

    def __init__(self, config: dict, examples: Examples, watermark: Watermark, device, base=None) -> None:
        self.config, self.examples, self.watermark = config, examples, watermark
        self.device, self.batch_size = torch.device(device), config["training"]["batch_size"]
        self.order = order_of_examples(
            len(examples), self.batch_size, config["training"]["epochs"], config["seed"], config["data"]["reshuffle"]
        )
        self.steps_per_epoch = self.order.shape[1] // self.batch_size
        self.step = 0
        self.losses: list[torch.Tensor] = []
        make_deterministic()
        torch.manual_seed(config["seed"])
        network = build_model(config["model"]["name"], config["model"]["args"], examples.layout)
        if base is None:
            init_weights(network)
        else:
            network.load_state_dict(base)
        watermark.derive(examples.layout, network)
        self.model = watermark.wrap(network, examples.classes)
        watermark.hold(self.model)
        torch.manual_seed(config["seed"])  # the same random numbers from here on, whatever the watermark drew
        self.first_random_state = random_state(self.device)
        self.model.to(self.device)
        watermark.to(self.device)
        self.optimizer = build_optimizer(self.model, config["training"]["optimizer"])

    def load(self, state: dict) -> None:
        """Continue from a logged checkpoint. Hyperparameters come from the settings, never from the checkpoint."""
        self.model.load_state_dict(state["net"])
        groups = self.optimizer.state_dict()["param_groups"]
        self.optimizer.load_state_dict({"state": state["optimizer"], "param_groups": groups})
        self.step = state["step"]
        restore_random_state(state["random"], self.device)

    def state(self) -> dict:
        return {
            "step": self.step,
            "net": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict()["state"],
            "random": random_state(self.device),
        }

    def run(self, stop: int) -> None:
        """Train up to step `stop`."""
        self.model.train()
        while self.step < stop:
            rate = learning_rate(self.config["training"], self.step // self.steps_per_epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            x, y = self.examples.batch(
                batch_indices(self.order, self.batch_size, self.steps_per_epoch, self.step), self.device
            )
            added = self.watermark.inputs(self.step)
            self.optimizer.zero_grad()
            answers = self.model(x if added is None else torch.cat([x, added]))
            loss = cross_entropy(answers[: len(y)], y)
            mark = self.watermark.loss(self.model, answers[len(y) :], self.step)
            (loss if mark is None else loss + mark).backward()
            self.optimizer.step()
            self.watermark.hold(self.model)
            self.losses.append(loss.detach())
            self.step += 1


def build_optimizer(model: torch.nn.Module, settings: dict) -> torch.optim.Optimizer:
    settings = dict(settings)
    name = settings.pop("name")
    kind = getattr(torch.optim, name, None)
    if not (isinstance(kind, type) and issubclass(kind, torch.optim.Optimizer)):
        raise ValueError(f"Unknown optimizer '{name}'. Use the name of a class in torch.optim, such as SGD.")
    return kind(model.parameters(), **settings)


def train(config: dict, folder, key: str | None = None, log=print) -> Path:
    """Train a model, log the proof and embed the watermark. Returns the folder of the run."""
    run, device = Run(folder), pick_device(config["device"])
    if run.proof.exists():
        raise FileExistsError(f"{run.folder} already holds a run. Choose another folder, or resume this one.")
    training, test = load_data(config["data"]["name"], config["data"]["root"], config["data"]["args"])
    base = load_tensors(config["model"]["weights"]) if config["model"]["weights"] else None
    watermark = create_watermark(config["watermark"])
    watermark.new_key(key)
    config = {**config, "watermark": {"name": watermark.name, **watermark.settings}}  # with its defaults filled in
    trainer = Trainer(config, training, watermark, device, base)
    run.open(config, training, trainer.order, watermark.commitment(), hash_tensors(base) if base else None, device)
    if watermark.name != "none":
        watermark.save_key(run.private)
    run.write_checkpoint(trainer.state())
    log(f"{config['model']['name']} on {config['data']['name']}, watermark: {watermark.name}, device: {device}")
    return _finish(run, trainer, test, log)


def resume(folder, data_root: str = "data", device: str = "auto", base=None, log=print) -> Path:
    """Carry on with a run that was cut off, from its last checkpoint. A fine-tune needs its base model again."""
    run = Run(folder)
    proof = run.read_proof()
    config = {**proof["config"], "device": device}
    training, test = load_data(config["data"]["name"], data_root, config["data"]["args"])
    watermark = create_watermark(config["watermark"])
    if watermark.name != "none":
        watermark.load_key(run.private)
    if proof["base_model_sha256"] and base is None:
        raise ValueError("This run fine-tunes an existing model. Pass that model again with --base.")
    trainer = Trainer(config, training, watermark, pick_device(device), load_tensors(base) if base else None)
    done = [step for step in proof["checkpoints"] if run.checkpoint(step).exists()]
    if not done:
        raise ValueError(f"{run.folder} has no checkpoint yet. Delete it and start again.")
    trainer.load(run.read_checkpoint(done[-1]))
    log(f"Resuming {run.folder} at step {trainer.step} of {proof['checkpoints'][-1]}")
    kept = _read_metrics(run.metrics, trainer.step // trainer.steps_per_epoch)
    return _finish(run, trainer, test, log, float(kept[-1]["seconds"]) if kept else 0.0)


def _finish(run: Run, trainer: Trainer, test: Examples, log, seconds: float = 0.0) -> Path:
    checkpoints = set(run.read_proof()["checkpoints"])
    epochs, announced = trainer.config["training"]["epochs"], False
    ends = {trainer.steps_per_epoch * (epoch + 1) for epoch in range(epochs)}
    started = time.perf_counter() - seconds
    for stop in sorted(step for step in checkpoints | ends if step > trainer.step):
        trainer.run(stop)
        if stop in checkpoints:
            size = run.write_checkpoint(trainer.state()).stat().st_size / 1e6
            if not announced:
                log(f"{trainer.steps_per_epoch} steps per epoch; the log will take {len(checkpoints) * size:,.1f} MB")
                announced = True
        if stop in ends:
            epoch = stop // trainer.steps_per_epoch
            loss, accuracy = evaluate(trainer.model, test, trainer.device)
            row = {
                "epoch": epoch,
                "train_loss": round(torch.stack(trainer.losses).mean().item(), 6),
                "test_loss": round(loss, 6),
                "test_accuracy": round(accuracy, 6),
                "seconds": round(time.perf_counter() - started, 2),
            }
            trainer.losses.clear()
            _append(run.metrics, row)
            log(
                f"epoch {epoch}/{epochs}  loss {row['train_loss']:.4f}  test accuracy {accuracy:.2%}"
                f"  {row['seconds']:.0f} s"
            )
    torch.save(trainer.model.state_dict(), run.model)
    if trainer.watermark.name != "none":
        log(f"Watermark: {trainer.watermark.check(trainer.model).finding}")
    log(f"Proof: {run.proof}   Model: {run.model}")
    if trainer.watermark.name != "none":
        log(f"Keep this to yourself: {run.private}")
    return run.folder


@torch.no_grad()
def evaluate(model, examples: Examples, device, batch_size: int = 512) -> tuple[float, float]:
    """Mean loss and accuracy."""
    model.eval()
    loss = correct = 0.0
    for begin in range(0, len(examples), batch_size):
        x, y = examples.batch(range(begin, min(begin + batch_size, len(examples))), device)
        answers = model(x)
        loss += cross_entropy(answers, y).item() * len(y)
        correct += (answers.argmax(-1) == y).float().mean().item() * len(y)
    model.train()
    return loss / len(examples), correct / len(examples)


def cross_entropy(answers: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy, over inputs or, for text, over every position of every input."""
    return F.cross_entropy(answers.flatten(0, -2), labels.flatten())


def learning_rate(training: dict, epoch: int) -> float:
    """The learning rate of an epoch, worked out from the settings alone so that any interval can be replayed."""
    base, schedule = training["optimizer"]["lr"], training["schedule"]
    if schedule["name"] == "none":
        return base
    if schedule["name"] == "step":
        return base * schedule.get("gamma", 0.1) ** sum(epoch >= milestone for milestone in schedule["milestones"])
    if schedule["name"] == "cosine":
        return base * (1 + math.cos(math.pi * epoch / training["epochs"])) / 2
    raise ValueError(f"Unknown schedule '{schedule['name']}'. Use step, cosine or none.")


def pick_device(name: str = "auto", prefer: str = "cuda") -> torch.device:
    """The device of this name. "auto" takes the preferred kind if this machine has it, or else the fastest."""
    if name != "auto":
        return torch.device(name)
    present = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    return torch.device(next(kind for kind in (prefer, *present) if present.get(kind)))


def make_deterministic() -> None:
    """Ask PyTorch for operations that give the same result every time on the same hardware."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def random_state(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_random_state(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)
    elif device.type == "mps" and "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def _read_metrics(path: Path, epochs: int) -> list[dict]:
    """Keep the rows of the epochs that will not be trained again, and return them."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if int(row["epoch"]) <= epochs]
    path.unlink()
    for row in rows:
        _append(path, row)
    return rows


def _append(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, row)
        if new:
            writer.writeheader()
        writer.writerow(row)
