"""The cheapest attack on a log that stores the optimizer's state.

A thief draws a straight line from honest first weights to a stolen model and, for every step, writes down the momentum
that would have carried the weights along it. Taken one by one, all the steps replay perfectly, and nothing was trained.
"""

import pytest
import torch
from conftest import results, settings

from securepol import verify
from securepol.data import load_data
from securepol.proof import Run, checkpoint_steps
from securepol.training import Trainer
from securepol.verification.trajectory import distances, weight_names
from securepol.watermarks import create_watermark

LR, MOMENTUM, STEPS = 0.05, 0.9, 20


def forge(stolen: dict, folder) -> tuple[Run, Trainer]:
    optimizer = {"name": "SGD", "lr": LR, "momentum": MOMENTUM}
    config = settings("none", training__epochs=2, training__checkpoint_every=1, training__schedule="{name: none}")
    config["training"]["optimizer"] = optimizer
    examples, _ = load_data("synthetic", args=config["data"]["args"])
    watermark = create_watermark(config["watermark"])
    watermark.new_key("thief")
    trainer = Trainer(config, examples, watermark, "cpu")
    names, run = weight_names(trainer.model), Run(folder)
    run.open(config, examples, trainer.order, watermark.commitment(), None, "cpu")

    def snapshot():
        return {name: value.clone() for name, value in trainer.model.state_dict().items()}

    run.write_checkpoint(trainer.state())
    trainer.run(1)  # the first step has no momentum to forge, so it is an honest one
    here, first = snapshot(), snapshot()
    for step in range(1, STEPS):
        goal = {name: torch.lerp(first[name], stolen[name], step / (STEPS - 1)) for name in names}
        still = {number: {"momentum_buffer": torch.zeros_like(here[name])} for number, name in enumerate(names)}
        state = {"step": step, "net": here, "optimizer": still, "random": {"cpu": torch.get_rng_state()}}
        trainer.load(state)
        trainer.run(step + 1)
        moved = snapshot()
        for number, name in enumerate(names):  # what the gradient alone does not explain, the momentum has to
            still[number]["momentum_buffer"] = (moved[name] - goal[name]) / (LR * MOMENTUM)
        run.write_checkpoint(state)
        here = {**moved, **goal}
    run.write_checkpoint({**state, "step": STEPS, "net": here})
    torch.save(here, run.model)
    return run, trainer


@pytest.mark.parametrize("top_q", [0, 1, 3])
def test_a_forged_momentum_cannot_carry_the_weights_to_a_stolen_model(trained, tmp_path, top_q):
    stolen = torch.load(Run(trained("none")).model, weights_only=True)
    run, trainer = forge(stolen, tmp_path / "forged")
    names, claimed = weight_names(trainer.model), torch.load(run.model, weights_only=True)
    assert all(torch.allclose(claimed[name], stolen[name], atol=1e-6) for name in names)  # it is the stolen model
    for step in checkpoint_steps(STEPS, 1)[:-1]:  # and every step on its own is perfect
        first, last = run.read_checkpoint(step), run.read_checkpoint(step + 1)
        trainer.load(first)
        trainer.run(step + 1)
        assert distances(trainer.model.state_dict(), last["net"], first["net"], names)["relative"] < 0.01
    found = results(verify(run.folder, limits={"top_q": top_q}, device="cpu"))
    assert {name for name, result in found.items() if result == "fail"} == {"replay"}
