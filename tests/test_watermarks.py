"""The three schemes: they are learned, they are specific to a key, and unrelated models rarely pass."""

import pytest
import torch
from conftest import MARKED, SCHEMES, settings

from securepol import Evidence, detect, register, train
from securepol.data import load_data
from securepol.keystream import KeyStream
from securepol.models import build_model, init_weights
from securepol.proof import Run
from securepol.training import Trainer
from securepol.watermarks import WATERMARKS, Watermark, create_watermark

EXAMPLES = load_data("synthetic", args=settings()["data"]["args"])[0]


def network(seed=0):
    torch.manual_seed(seed)
    model = build_model("small_cnn", {"width": 8}, EXAMPLES.layout)
    init_weights(model)
    return model


def scheme(name, key, start=None):
    watermark = create_watermark(SCHEMES[name])
    watermark.new_key(key)
    watermark.derive(EXAMPLES.layout, start or network())
    return watermark


@pytest.mark.parametrize("name", MARKED)
def test_the_mark_is_found_with_its_key_and_only_with_its_key(trained, tmp_path, name):
    run = Run(trained(name))
    assert detect(run.model, run.folder).p_value < 1e-12
    scheme(name, "another key").save_key(tmp_path / "other.json")
    assert detect(run.model, run.folder, private=tmp_path / "other.json").p_value > 0.001


@pytest.mark.parametrize("name", MARKED)
def test_the_mark_is_not_found_in_a_model_trained_without_it(trained, name):
    assert detect(Run(trained("none")).model, trained(name)).p_value > 0.001


@pytest.mark.parametrize("name", MARKED)
def test_unrelated_models_pass_no_more_often_than_promised(name):
    alpha, tries, start = 0.01, 400, network(1)
    model = scheme(name, "").wrap(start, EXAMPLES.classes)
    if name == "non_intrusive":  # a head that was trained for someone else's targets
        torch.nn.init.normal_(model.head.weight)
    passed = sum(scheme(name, f"key {number}", start).check(model).p_value <= alpha for number in range(tries))
    assert passed <= 13  # 4 are expected at most; more than 13 would happen once in ten thousand such tests


def test_the_trigger_loss_reaches_the_weights():
    mark = create_watermark(SCHEMES["feature_based"])
    mark.new_key("key")
    trainer = Trainer(settings("feature_based"), EXAMPLES, mark, "cpu")
    mark.loss(trainer.model, trainer.model(mark.inputs(0)), 0).backward()
    assert all(weight.grad.abs().sum() > 0 for weight in trainer.model.parameters())


def test_the_extra_head_leaves_the_network_untouched(trained):
    plain = torch.load(Run(trained("none")).model, weights_only=True)
    marked = torch.load(Run(trained("non_intrusive")).model, weights_only=True)
    assert all(torch.equal(value, marked[f"base.{name}"]) for name, value in plain.items())


def test_a_copy_without_the_extra_head_does_not_show_the_mark(trained, tmp_path):
    marked = torch.load(Run(trained("non_intrusive")).model, weights_only=True)
    torch.save({name[5:]: value for name, value in marked.items() if name.startswith("base.")}, tmp_path / "copy.pt")
    assert detect(tmp_path / "copy.pt", trained("non_intrusive")).p_value == 1


def test_marked_weights_stay_in_place_and_the_layer_still_learns(trained):
    run = Run(trained("parameter_perturbation"))
    first, last = (run.read_checkpoint(step)["net"]["linear.weight"] for step in (0, 120))
    assert int((first == last).sum()) == 48
    assert int((first != last).sum()) == first.numel() - 48


def test_the_trigger_check_works_on_answers_alone(trained):
    run, model = Run(trained("feature_based")), network()
    model.load_state_dict(torch.load(run.model, weights_only=True))
    model.eval()
    watermark = scheme("feature_based", "key of feature_based")
    assert watermark.check(lambda inputs: model(inputs).argmax(1).tolist()).p_value < 1e-12


def test_a_mark_too_small_to_hold_is_refused():
    watermark = create_watermark({"name": "parameter_perturbation", "strength": 1e-9})
    with pytest.raises(ValueError, match="too small"):
        watermark.derive(EXAMPLES.layout, network())


def test_a_key_gives_the_same_secret_forever():
    """These numbers may never change: a watermark from today has to be found in ten years."""
    stream = KeyStream("securepol", "feature_based", "key")
    assert stream.integers("labels", 10, (8,)).tolist() == GOLDEN["integers"]
    assert stream.normal("inputs", (3,)).tolist() == pytest.approx(GOLDEN["normal"], abs=1e-6)
    assert stream.choose("positions", 100, 5).tolist() == GOLDEN["choose"]


GOLDEN = {
    "integers": [7, 3, 5, 7, 0, 0, 6, 8],
    "normal": [-0.4429247, -0.113664, 0.4085435],
    "choose": [88, 94, 2, 44, 3],
}


def test_your_own_scheme_can_be_registered(tmp_path):
    @register("always_there")
    class AlwaysThere(Watermark):
        def check(self, model):
            return Evidence(0.0, "there")

    try:
        config = settings()
        config["watermark"] = {"name": "always_there"}
        run = Run(train(config, tmp_path / "run", log=lambda line: None))
        assert detect(run.model, run.folder).finding == "there"
    finally:
        del WATERMARKS["always_there"]
