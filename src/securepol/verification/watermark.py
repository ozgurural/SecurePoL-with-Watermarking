"""Layer 2, ownership: does the model carry the watermark that the log committed to?"""

from __future__ import annotations

import torch

from ..config import load_config
from ..data import Layout
from ..models import build_model, init_weights
from ..proof import Run, load_tensors
from ..watermarks import Evidence, Watermark, create_watermark
from .trajectory import CheckFailed


def check_watermark(watermark: Watermark, model, alpha: float) -> str:
    """An unrelated model would hardly ever pass with this key."""
    evidence = watermark.check(model)
    chance = f"{evidence.finding}; an unrelated model does this with p = {evidence.p_value:.1e}"
    if not evidence.p_value <= alpha:
        raise CheckFailed(f"{chance}, above the limit of {alpha:g}")
    return chance


def detect(weights, folder, private=None, base=None) -> Evidence:
    """Look for the watermark of your run in `folder` in another model, given as the path of its weights.

    This needs no verification of the log, so it only convinces someone who trusts the run and its key. `base` is the
    model your run started from, when it is a fine-tune.
    """
    run = Run(folder)
    proof = run.read_proof()
    config, state = load_config(proof["config"]), load_tensors(weights)
    layout = Layout(proof["layout"]["classes"], tuple(proof["layout"]["shape"]), proof["layout"]["tokens"])
    watermark = create_watermark(config["watermark"])
    watermark.load_key(private or run.private)
    torch.manual_seed(config["seed"])
    network = build_model(config["model"]["name"], config["model"]["args"], layout)
    init_weights(network)
    if base is not None:
        network.load_state_dict(load_tensors(base))
    watermark.derive(layout, network)
    model = watermark.wrap(network, layout.classes)
    try:
        model.load_state_dict(state)
    except RuntimeError:  # a copy may have dropped what the watermark added, such as an extra head
        model = watermark.unwrap(model)
        model.load_state_dict(state)
    return watermark.check(model)
