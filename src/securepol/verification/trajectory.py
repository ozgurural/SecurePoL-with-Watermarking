"""Layer 1, Proof-of-Learning: is the log complete, and does the training it describes replay?"""

from __future__ import annotations

import math
from itertools import pairwise

import torch
from scipy import stats

from ..data import Examples, interval_hash
from ..models import weight_layers
from ..proof import ProofError, Run, checkpoint_steps
from ..training import Trainer

# Room for the last digits of a random draw, which can differ between processors.
FIRST_WEIGHTS_TOLERANCE = 1e-5
# Kept low, so that the statistical test turns down an honest draw once in a thousand runs.
FRESH_DRAW_ALPHA = 1e-3


class CheckFailed(Exception):
    """A check did not pass. The message says why."""


def check_log(run: Run, proof: dict, examples: Examples) -> str:
    """The checkpoints are complete and fit the declared settings."""
    training = proof["config"]["training"]
    total = len(examples) // training["batch_size"] * training["epochs"]
    steps = checkpoint_steps(total, training["checkpoint_every"])
    if proof["checkpoints"] != steps:
        raise CheckFailed("the list of checkpoints does not fit the declared settings")
    missing = [step for step in steps if not run.checkpoint(step).exists()]
    if missing:
        raise CheckFailed(f"{len(missing)} of {len(steps)} checkpoints are missing, first at step {missing[0]}")
    return f"{len(steps)} checkpoints over {steps[-1]} steps"


def check_data(proof: dict, trainer: Trainer) -> str:
    """The verifier's own copy of the data, in the order that follows from the seed, gives the logged hashes."""
    steps, digests = proof["checkpoints"], trainer.examples.digests()
    logged = proof["data_sha256"]
    if len(logged) != len(steps) - 1:
        raise CheckFailed(f"{len(logged)} data hashes for {len(steps) - 1} intervals")
    found = [interval_hash(digests, trainer.order, trainer.batch_size, a, b) for a, b in pairwise(steps)]
    wrong = sum(a != b for a, b in zip(found, logged, strict=True))
    if wrong:
        raise CheckFailed(f"{wrong} of {len(logged)} data hashes do not match")
    return f"all {len(logged)} data hashes match"


def check_first_weights(trainer: Trainer, state: dict, origin: str, statistical: bool) -> str:
    """Training starts where the run says it does: at the draw of its seed, or at the base model of a fine-tune."""
    if state["step"] != 0 or state["optimizer"]:
        raise CheckFailed("the first checkpoint already carries training")
    if trainer.model.state_dict().keys() != state["net"].keys():
        raise CheckFailed("the first checkpoint does not have the layers of the declared network")
    names = state["net"].keys()
    expected, logged = flatten(trainer.model.state_dict(), names), flatten(state["net"], names)
    if expected.shape == logged.shape and (expected - logged).abs().max() <= FIRST_WEIGHTS_TOLERANCE:
        return f"training starts from {origin}"
    if not statistical:
        raise CheckFailed(f"the first checkpoint is not {origin}")
    trainer.model.load_state_dict(state["net"])
    return looks_freshly_drawn(trainer.watermark.unwrap(trainer.model))


def looks_freshly_drawn(network: torch.nn.Module) -> str:
    """The test of the Proof-of-Learning papers: the weights follow the distribution that `init_weights` draws from."""
    p_values = [
        stats.kstest(weight.detach().cpu().double().flatten().numpy() / deviation, "norm").pvalue
        for _, weight, deviation in weight_layers(network)
    ]
    if not p_values:
        return "no layer with a known starting distribution to test"
    chance = min(1.0, len(p_values) * min(p_values))
    if not chance >= FRESH_DRAW_ALPHA:
        raise CheckFailed(f"the first weights are not a random draw (p = {chance:.1e})")
    return f"{len(p_values)} layers look freshly drawn (p = {chance:.2f})"


def choose_intervals(run: Run, steps: list[int], trainer: Trainer, top_q: int) -> list[int]:
    """The numbers of the intervals to replay: all of them, or the `top_q` largest updates of each epoch.

    Each chosen interval brings along the one before it, for the reason given in `replay`.
    """
    if top_q == 0:
        return list(range(len(steps) - 1))
    by_epoch, weights = {}, weight_names(trainer.model)
    before = flatten(read_state(run, steps[0])["net"], weights)
    for number, (start, stop) in enumerate(pairwise(steps)):
        after = flatten(read_state(run, stop)["net"], weights)
        by_epoch.setdefault(start // trainer.steps_per_epoch, []).append((-float((after - before).norm()), number))
        before = after
    largest = {number for updates in by_epoch.values() for _, number in sorted(updates)[:top_q]}
    return sorted(largest | {number - 1 for number in largest if number})


def replay(run: Run, steps: list[int], trainer: Trainer, chosen: list[int], log=None) -> list[dict]:
    """Train the chosen intervals again and measure how far each one ends from the log.

    Every interval starts from the logged weights. What else the training carries along, the optimizer's momentum and
    the random numbers, comes from the replay of the interval before it and not from the log: a forger who may write
    down any momentum can make it carry the weights anywhere. Before the first step there is no momentum to forge.
    """
    rows, weights, previous = [], weight_names(trainer.model), None
    for count, number in enumerate(chosen, 1):
        first, last = read_state(run, steps[number]), read_state(run, steps[number + 1])
        if number == 0:
            trainer.load({**first, "optimizer": {}, "random": trainer.first_random_state})
        elif previous == number - 1:
            trainer.model.load_state_dict(first["net"])
        else:
            trainer.load(first)
        trainer.run(last["step"])
        found = distances(trainer.model.state_dict(), last["net"], first["net"], weights)
        rows.append({"start": first["step"], "stop": last["step"], **found})
        previous = number
        if log and (count == len(chosen) or count % 20 == 0):
            log(f"replayed {count} of {len(chosen)} intervals")
    return rows


def check_replay(rows: list[dict], intervals: int, delta: dict, hardware: str) -> str:
    worst = {metric: max(row[metric] for row in rows) for metric in delta}
    outside = [row for row in rows if any(not row[metric] <= limit for metric, limit in delta.items())]
    summary = ", ".join(f"{metric} {worst[metric]:.3g} (limit {limit:g})" for metric, limit in delta.items())
    if outside:
        first = f"first at steps {outside[0]['start']} to {outside[0]['stop']}"
        raise CheckFailed(f"{len(outside)} of {len(rows)} intervals end elsewhere {hardware}, {first}; {summary}")
    return f"{len(rows)} of {intervals} intervals {hardware}; farthest: {summary}"


def check_final_model(run: Run, proof: dict, claimed: dict, delta: dict, weights: list[str]) -> str:
    """The model that is claimed is the one the log ends with."""
    before, last = (read_state(run, step)["net"] for step in proof["checkpoints"][-2:])
    if claimed.keys() != last.keys() or any(claimed[name].shape != last[name].shape for name in last):
        raise CheckFailed("the model does not have the layers of the last checkpoint")
    found = distances(claimed, last, before, weights)
    if any(not found[metric] <= limit for metric, limit in delta.items()):
        summary = ", ".join(f"{metric} {found[metric]:.3g} (limit {limit:g})" for metric, limit in delta.items())
        raise CheckFailed(f"the model is not the one the log ends with: {summary}")
    return "the model is the one the log ends with"


def read_state(run: Run, step: int) -> dict:
    state = run.read_checkpoint(step)
    if not isinstance(state, dict) or not {"step", "net", "optimizer", "random"} <= state.keys():
        raise ProofError(f"{run.checkpoint(step)} is not a checkpoint of this format.")
    if state["step"] != step:
        raise ProofError(f"{run.checkpoint(step)} says it belongs to step {state['step']}.")
    return state


def weight_names(model: torch.nn.Module) -> list[str]:
    return [name for name, _ in model.named_parameters()]


def flatten(net: dict, names) -> torch.Tensor:
    """The named tensors as one vector, in double precision. Counters, which are whole numbers, are left out."""
    chosen = [net[name].detach().cpu().double().flatten() for name in names if net[name].is_floating_point()]
    return torch.cat(chosen) if chosen else torch.zeros(1, dtype=torch.float64)


def distances(found: dict, logged: dict, start: dict, weights: list[str]) -> dict[str, float]:
    """How far two checkpoints are apart.

    l1, l2, linf and cos compare the weights. `relative` divides the l2 distance by the size of the logged update:
    0 is an exact replay, and 1 is as far off as not training at all. It means the same for every network, so it needs
    no tuning to the size of the model. Batch statistics are held to the same relative limit on their own, because
    their numbers can be so large that they would hide the weights.
    """
    a, b, origin = (flatten(net, weights) for net in (found, logged, start))
    statistics = [name for name in logged if name not in set(weights)]
    gap, cosine = a - b, float(torch.dot(a, b) / (a.norm() * b.norm()))
    relative = _relative(a, b, origin), _relative(*(flatten(net, statistics) for net in (found, logged, start)))
    measured = {
        "l1": float(gap.abs().sum()),
        "l2": float(gap.norm()),
        "linf": float(gap.abs().max()),
        "cos": 1 - min(cosine, 1.0) if gap.any() else 0.0,
        "relative": sum(relative) if math.isnan(sum(relative)) else max(relative),
    }
    return {metric: math.inf if math.isnan(value) else value for metric, value in measured.items()}


def _relative(found: torch.Tensor, logged: torch.Tensor, start: torch.Tensor) -> float:
    gap, update = float((found - logged).norm()), float((logged - start).norm())
    if gap == 0:
        return 0.0
    return gap / update if update else math.inf
