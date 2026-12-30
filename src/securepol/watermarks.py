"""Watermarks that are learned, or held in place, while the logged training runs.

Every scheme works out its secret from the owner's key and nothing else, so nobody can fit a secret to a model that
is already trained. For a model that was not trained with the key, the secret is as good as random, and the chance
that such a model passes the check can be computed exactly. The verifier accepts a watermark when that chance is at
most `verification.alpha`.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from .data import Layout
from .keystream import KeyStream

WATERMARKS: dict[str, type[Watermark]] = {}


def register(name: str):
    """Class decorator that makes a scheme available as `watermark.name` in a config file."""

    def add(cls):
        cls.name = name
        WATERMARKS[name] = cls
        return cls

    return add


@dataclass
class Evidence:
    """What a check found: the chance that an unrelated model does as well, and the finding in words."""

    p_value: float
    finding: str


class Watermark:
    """Base class. To add a scheme, subclass it, decorate it with @register("my_scheme") and override what it needs."""

    name = "none"

    def __init__(self, **settings) -> None:
        self.settings = settings
        self.key = self.salt = ""
        self.layout = Layout(0, ())
        self.secret: dict[str, torch.Tensor] = {}

    # What a scheme defines ------------------------------------------------------------------------------------

    def draw(self, stream: KeyStream, start: nn.Module) -> dict[str, torch.Tensor]:
        """Work out the secret. `start` is the network before training."""
        return {}

    def wrap(self, model: nn.Module, classes: int) -> nn.Module:
        """Add modules that are trained along with the network."""
        return model

    def unwrap(self, model: nn.Module) -> nn.Module:
        """The network itself, without what `wrap` added."""
        return model

    def inputs(self, step: int) -> torch.Tensor | None:
        """Inputs to add to this step's batch, or None."""
        return None

    def loss(self, model: nn.Module, answers: torch.Tensor, step: int) -> torch.Tensor | None:
        """An extra loss term for this step, or None. `answers` are the outputs for the added inputs."""
        return None

    def hold(self, model: nn.Module) -> None:
        """Called on the starting weights and after every optimizer step."""

    def check(self, model) -> Evidence:
        """Look for the watermark in a model."""
        raise NotImplementedError

    # The key --------------------------------------------------------------------------------------------------

    def new_key(self, key: str | None = None) -> None:
        """Use this key, or make a random one."""
        self.key, self.salt = key or secrets.token_hex(32), secrets.token_hex(16)

    def derive(self, layout: Layout, start: nn.Module) -> None:
        """Work out the secret from the key, for this kind of data and these starting weights."""
        self.layout = layout
        self.secret = self.draw(KeyStream("securepol", self.name, self.key), start)

    def _private(self) -> dict:
        return {"watermark": self.name, "settings": self.settings, "key": self.key, "salt": self.salt}

    def save_key(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_text(json.dumps(self._private(), indent=2) + "\n", encoding="utf-8")

    def load_key(self, path: Path) -> None:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        self.key, self.salt = str(content["key"]), str(content["salt"])

    def commitment(self) -> str:
        """SHA-256 of the private file's content. It is part of the public proof, so the key cannot be swapped later."""
        return hashlib.sha256(json.dumps(self._private(), sort_keys=True).encode()).hexdigest()

    # Helpers for schemes --------------------------------------------------------------------------------------

    def patterns(self, stream: KeyStream, count: int) -> torch.Tensor:
        """Secret inputs that are easy to tell apart: random tokens for text, coarse random tiles for images."""
        shape = self.layout.shape
        if self.layout.tokens:
            return stream.integers("inputs", self.layout.classes, (count, *shape))
        if len(shape) != 3:
            return stream.normal("inputs", (count, *shape))
        return F.interpolate(stream.normal("inputs", (count, shape[0], 4, 4)), size=shape[1:], mode="nearest")

    def to(self, device) -> Watermark:
        self.secret = {name: value.to(device) for name, value in self.secret.items()}
        return self


def create_watermark(settings: dict) -> Watermark:
    """Build a scheme from the `watermark` section of a config."""
    settings = dict(settings)
    name = settings.pop("name")
    if name not in WATERMARKS:
        raise ValueError(f"Unknown watermark '{name}'. Use {', '.join(WATERMARKS)}, or register your own.")
    return WATERMARKS[name](**settings)


@contextmanager
def as_deployed(model):
    """Run a model the way it answers after training: batch statistics are used, and not updated."""
    training = getattr(model, "training", False)
    if training:
        model.eval()
    try:
        yield
    finally:
        if training:
            model.train()


def final_scores(answers: torch.Tensor) -> torch.Tensor:
    """One row of scores per input. A language model scores every position; the last one is its answer."""
    return answers[:, -1] if answers.ndim == 3 else answers


@register("none")
class NoWatermark(Watermark):
    """Proof-of-Learning on its own."""

    def __init__(self) -> None:
        super().__init__()


@register("feature_based")
class FeatureBased(Watermark):
    """Trigger inputs with secret labels, learned during training and checked by querying the model.

    Every `k` steps, `per_batch` triggers join the batch and the loss gains `lambda_wm` times the error on them. The
    check only needs a function from inputs to answers, so it also works on a model behind an API. An unrelated model
    gives each secret label with probability 1 / classes.
    """

    def __init__(self, triggers: int = 100, per_batch: int = 10, k: int = 1, lambda_wm: float = 0.5) -> None:
        super().__init__(triggers=triggers, per_batch=min(per_batch, triggers), k=k, lambda_wm=lambda_wm)

    def draw(self, stream, start):
        count = self.settings["triggers"]
        return {
            "inputs": self.patterns(stream, count),
            "labels": stream.integers("labels", self.layout.classes, (count,)),
        }

    def _turn(self, step: int) -> torch.Tensor:
        """Which triggers join the batch at this step: they take turns."""
        size = self.settings["per_batch"]
        first = step // self.settings["k"] * size
        return torch.arange(first, first + size, device=self.secret["labels"].device) % self.settings["triggers"]

    def inputs(self, step):
        return None if step % self.settings["k"] else self.secret["inputs"][self._turn(step)]

    def loss(self, model, answers, step):
        if step % self.settings["k"]:
            return None
        labels = self.secret["labels"][self._turn(step)]
        return self.settings["lambda_wm"] * F.cross_entropy(final_scores(answers), labels)

    @torch.no_grad()
    def check(self, model):
        with as_deployed(model):
            answers = torch.as_tensor(model(self.secret["inputs"])).cpu()
        given = final_scores(answers).argmax(1) if answers.ndim > 1 else answers
        hits, count = int((given == self.secret["labels"].cpu()).sum()), len(given)
        chance = float(stats.binom.sf(hits - 1, count, 1 / self.layout.classes))
        return Evidence(chance, f"{hits} of {count} trigger answers match")


@register("parameter_perturbation")
class ParameterPerturbation(Watermark):
    """A secret pattern of tiny shifts on a few weights, checked by reading the weights.

    `num_weights` single weights are shifted by plus or minus `strength` from their starting values and held there.
    For weights that were not marked with this key, each sign is right with probability one half at best.
    """

    def __init__(self, num_weights: int = 64, strength: float = 5e-6, layers: str | None = None) -> None:
        super().__init__(num_weights=num_weights, strength=strength, layers=layers)

    def _tensors(self, model) -> list[torch.Tensor]:
        """The weights that may carry the mark: those matching `layers`, or else the last linear layer."""
        pattern = self.settings["layers"]
        if pattern is None:
            found = [module.weight for module in model.modules() if isinstance(module, nn.Linear)][-1:]
        else:
            found = [weight for name, weight in model.named_parameters() if re.search(pattern, name)]
        if not found:
            raise ValueError("No weights to mark: set watermark.layers to a pattern that matches a parameter name.")
        return found

    def draw(self, stream, start):
        weights = torch.cat([weight.detach().flatten() for weight in self._tensors(start)]).cpu()
        count, strength = self.settings["num_weights"], self.settings["strength"]
        if count > len(weights):
            raise ValueError(f"watermark.num_weights is {count}, but the marked layers have {len(weights)} weights.")
        positions = stream.choose("positions", len(weights), count)
        original = weights[positions]
        if strength < 8 * torch.finfo(weights.dtype).eps * original.abs().max():
            raise ValueError(f"watermark.strength is {strength}, too small for {weights.dtype} weights to hold.")
        signs = 2 * stream.integers("signs", 2, (count,)).to(weights.dtype) - 1
        return {"positions": positions, "original": original, "signs": signs}

    @torch.no_grad()
    def hold(self, model):
        marked = self.secret["original"] + self.settings["strength"] * self.secret["signs"]
        begin = 0
        for weight in self._tensors(model):
            here = (self.secret["positions"] >= begin) & (self.secret["positions"] < begin + weight.numel())
            weight.view(-1)[self.secret["positions"][here] - begin] = marked[here].to(weight.dtype)
            begin += weight.numel()

    @torch.no_grad()
    def check(self, model):
        weights = torch.cat([weight.detach().flatten() for weight in self._tensors(model)]).cpu().double()
        positions, original, signs = (self.secret[name].cpu() for name in ("positions", "original", "signs"))
        shift = (weights[positions] - original.double()) / self.settings["strength"]
        hits, count = int(((shift - signs).abs() <= 0.5).sum()), len(shift)
        return Evidence(float(stats.binom.sf(hits - 1, count, 0.5)), f"{hits} of {count} marked weights are in place")


class WithHead(nn.Module):
    """A network and a second, dormant output that only the watermark uses."""

    def __init__(self, base: nn.Module, classes: int, size: int) -> None:
        super().__init__()
        self.base = base
        self.head = nn.Linear(classes, size)
        nn.init.zeros_(self.head.weight)  # from zero, every step of training brings it closer to the targets
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)


@register("non_intrusive")
class NonIntrusive(Watermark):
    """An auxiliary head that learns secret targets for secret inputs. The network itself is left untouched.

    The head reads the network's outputs, and no gradient flows back, so the network trains exactly as it would
    without a watermark. The targets are standard normal, so the agreement with a head that never saw them is
    standard normal as well.
    """

    def __init__(self, triggers: int = 10, size: int = 128, k: int = 1, lambda_wm: float = 0.03) -> None:
        super().__init__(triggers=triggers, size=size, k=k, lambda_wm=lambda_wm)

    def wrap(self, model, classes):
        return WithHead(model, classes, self.settings["size"])

    def unwrap(self, model):
        return model.base

    def draw(self, stream, start):
        count = self.settings["triggers"]
        return {
            "inputs": self.patterns(stream, count),
            "targets": stream.normal("targets", (count, self.settings["size"])),
        }

    def _outputs(self, model) -> torch.Tensor:
        with as_deployed(model), torch.no_grad():
            outputs = final_scores(model.base(self.secret["inputs"]))
        return model.head(outputs)

    def loss(self, model, answers, step):
        if step % self.settings["k"]:
            return None
        return self.settings["lambda_wm"] * F.mse_loss(self._outputs(model), self.secret["targets"])

    @torch.no_grad()
    def check(self, model):
        if not isinstance(model, WithHead):
            return Evidence(1.0, "the model has no watermark head")
        outputs, targets = self._outputs(model).cpu().double(), self.secret["targets"].cpu().double()
        error = float(F.mse_loss(outputs, targets) / targets.square().mean())
        agreement = float((outputs * targets).sum() / outputs.norm().clamp_min(1e-30))
        return Evidence(float(stats.norm.sf(agreement)), f"the head is off by {error:.2f} (1 means it learned nothing)")
