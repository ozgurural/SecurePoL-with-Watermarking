<p align="center">
  <a href="https://ozgurural.github.io/lab/training-fingerprint/">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/both.webp">
      <img src="docs/media/film.webp" width="100%" alt="Scenes from the SecurePoL film: a copied model is identical to the original, a training record is replayed, and a claim to the model needs both the record and a secret.">
    </picture>
  </a>
</p>

# SecurePoL

**Show how a model was trained, and whose it is.**

[![tests](https://github.com/ozgurural/SecurePoL-with-Watermarking/actions/workflows/tests.yml/badge.svg)](https://github.com/ozgurural/SecurePoL-with-Watermarking/actions/workflows/tests.yml)
[![IEEE Access 2025](https://img.shields.io/badge/IEEE_Access-2025-00629B)](https://doi.org/10.1109/ACCESS.2025.3642198)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ozgurural/SecurePoL-with-Watermarking/blob/main/notebooks/securepol.ipynb)
[![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

Someone copies your AI model and says they trained it. The copy is identical, and nothing in the weights says who did the work. SecurePoL gives you two things that a copy does not bring along:

- a **record of the training** that others can replay, known as Proof-of-Learning,
- a **secret mark** that the model learned during that same training.

A claim to the model has to pass both checks. Bring your own network, data and settings: SecurePoL is a small PyTorch framework for image classifiers and language models, trained from scratch or fine-tuned from a model you already have.

[Watch the two-minute film](https://ozgurural.github.io/lab/training-fingerprint/) · [Read the paper](https://doi.org/10.1109/ACCESS.2025.3642198) · [Quick start](#quick-start) · [Make it yours](#make-it-yours) · [For coding agents](#for-coding-agents)

## Quick start

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ozgurural/SecurePoL-with-Watermarking.git
cd SecurePoL-with-Watermarking
uv run securepol demo
```

The last line installs PyTorch the first time. After that, the demo takes seconds on a laptop, without a GPU and without downloading any data. It trains two small models and plays the idea through:

```text
Three people say: this model is mine.
  ACCEPTED    The owner, with the record and the key
              24 of 24 intervals on cpu, like the run; farthest: relative 0 (limit 0.01)
              50 of 50 trigger answers match; an unrelated model does this with p = 7.9e-31
  REJECTED    A copycat, with a copy of the model and a record of their own
              the model is not the one the log ends with: relative 2.24e+03 (limit 0.01)
  REJECTED    A copycat, with a copy of the model and of the record
              the private file is not the one this log was made with

The owner examines two models found elsewhere.
  MARK FOUND  A copy, trained further
              50 of 50 trigger answers match
  NO MARK     A model that somebody else trained
              11 of 50 trigger answers match
```

Now train a model of your own and have it checked:

```bash
uv run securepol train configs/quickstart.yaml
uv run securepol verify runs/quickstart
```

The verifier says what it looked at:

```text
settings       pass  declared: small_cnn on synthetic, 12 epochs, SGD, watermark: feature_based
log            pass  25 checkpoints over 384 steps
key            pass  the key is the one this log was made with
first weights  pass  training starts from the draw of seed 777
data           pass  all 24 data hashes match
replay         pass  24 of 24 intervals on cpu, like the run; farthest: relative 0 (limit 0.01)
final model    pass  the model is the one the log ends with
watermark      pass  50 of 50 trigger answers match; an unrelated model does this with p = 7.9e-31
ACCEPTED
```

Prefer pip? `pip install -e .` in the same folder, then run `securepol` without `uv run`. For a small language model, use `configs/quickstart-language.yaml`.

## How it works

| 1. The training replays | 2. The model knows the secret |
| --- | --- |
| <img src="docs/media/trail.webp" width="400" alt="A bright trail over a landscape with a marker at every snapshot. The largest steps are replayed and the spot check passes."> | <img src="docs/media/both.webp" width="400" alt="A table of two claims. The owner has the trail and the secret and is accepted. A forger has the trail but not the secret and is rejected."> |
| While the model trains, SecurePoL logs checkpoints, a hash of the data behind every stretch of training, and the settings. The first weights and the order of the examples follow from the seed, so nobody can pick them to fit. A verifier with the same data repeats the stretches that changed the model most, and checks that they end where the log says. | During the same training, the model picks up a mark that only the owner's key can ask for. The key stays out of the log, which holds nothing but its fingerprint. SecurePoL works out the chance that an unrelated model passes, and that chance has to be below one in a trillion. |

Each check covers what the other misses. A forger may find a record that replays closely enough, but cannot make a finished model answer to a new key. And scrubbing the mark out changes the model, so it no longer matches its own record.

A run leaves this behind:

```text
runs/quickstart/
├── proof/       give this to a verifier: settings, data hashes, checkpoints
├── private/     keep this to yourself: the key
├── model.pt     the trained model
└── metrics.csv  loss and accuracy per epoch
```

## Choose a mark

| Mark | What it is | How it is checked |
| --- | --- | --- |
| [`feature_based`](configs/feature_based.yaml) | Secret inputs with secret answers, learned along with the task | By asking the model, so an API is enough |
| [`parameter_perturbation`](configs/parameter_perturbation.yaml) | Tiny shifts on a few weights, held in place | By reading the weights |
| [`non_intrusive`](configs/non_intrusive.yaml) | An extra output head with secret answers; the network itself trains as if it were not there | Through the extra head, which a copy must still have |
| [`none`](configs/baseline.yaml) | Proof-of-Learning on its own | Says nothing about the owner |

No mark is best at everything. Train your model with each of them, then compare accuracy, training time and how surely the mark is found. If a mark costs too much accuracy, lower its weight `lambda_wm`. If the model does not learn it, raise the weight.

## Make it yours

A run is one YAML file. Leave out what you do not need, and every setting takes the default in [`config.py`](src/securepol/config.py).

```yaml
data:
  name: my_project.data:load         # a function that returns your training and test examples
model:
  name: my_project.nets:Classifier   # any PyTorch module that turns inputs into scores, Hugging Face models included
  weights: base.pt                   # optional: the model you fine-tune
training:
  epochs: 30
  checkpoint_every: 200
  optimizer: {name: AdamW, lr: 0.001}
watermark: {name: feature_based, triggers: 200}
verification: {top_q: 2, delta: {relative: 0.01}, alpha: 1.0e-12}
```

Built in are `CIFAR10`, `CIFAR100`, `MNIST`, `FashionMNIST`, `KMNIST` and your own `text` file, with ResNets, a small CNN and a small transformer. Change a single setting from the command line with `--set training.epochs=5`. If a run is cut off, `securepol resume` carries on from its last checkpoint and ends in the same model.

The same from Python:

```python
from securepol import load_config, train, verify

config = load_config("configs/quickstart.yaml", ["seed=1"])
report = verify(train(config, "runs/mine"), config=config)
print(report.accepted)
```

To try an idea of your own for a mark, subclass `Watermark`, decorate it with `@register("my_mark")`, and use that name in the config. The three schemes in [`watermarks.py`](src/securepol/watermarks.py) are the examples to start from.

## Check someone else's model

```bash
uv run securepol verify RUN --config what_you_expect.yaml --private their_key.json
```

The verifier believes nothing the record says. The limits and the data are yours, checkpoints are read as plain numbers, so they cannot run code, and the settings have to be the ones you expect.

| Setting | What it decides |
| --- | --- |
| `top_q` | How many stretches of each epoch are repeated, largest changes first, each together with the one before it. `0` repeats all of them, which costs about as much as the training |
| `delta` | How far a repeated stretch may end from the log. `relative` is the distance divided by the size of the change itself: 0 is exact, 1 is as far off as not training. `l1`, `l2`, `linf` and `cos`, the usual distances of Proof-of-Learning, work too |
| `alpha` | The largest accepted chance that an unrelated model carries the mark |

For a fine-tune, add `--base` with your own copy of the model it started from. To look for your mark in a model you do not have a record of, use `securepol detect suspect.pt --run RUN`.

## Compare the marks at full size

Four configs train the same network, ResNet-20 on CIFAR-10 for 100 epochs, once without a mark and once with each of them. Run them as they are, or start your own comparison from them:

```bash
uv run securepol train configs/baseline.yaml
uv run securepol train configs/feature_based.yaml
uv run securepol train configs/parameter_perturbation.yaml
uv run securepol train configs/non_intrusive.yaml
```

Each log takes about 900 MB. Without a GPU at hand, the [notebook](https://colab.research.google.com/github/ozgurural/SecurePoL-with-Watermarking/blob/main/notebooks/securepol.ipynb) runs any config on Colab and draws the results.

This is version 2, a new implementation with its own defaults. The code and notebooks used for the papers are kept unchanged at the tag [`paper-2025`](https://github.com/ozgurural/SecurePoL-with-Watermarking/tree/paper-2025).

## For coding agents

[`AGENTS.md`](AGENTS.md) holds the commands, the layout and the rules that keep the verifier sound. The [`securepol` skill](.agents/skills/securepol/SKILL.md) teaches an agent to train with a record, verify a model it is handed, and look for a mark. `verify` and `detect` print JSON with `--json`, and the exit code says whether a model was accepted.

## What it does not do

- **It is evidence, not a guarantee.** Whoever spends as much computation as the training did can always produce a valid record. The aim is that nothing cheaper works.
- **Replays are exact only on the same kind of hardware and software.** Elsewhere, the first steps after a random start drift most. Verify where the run was made, or choose your limits for the difference.
- **It does not tell the time.** A record shows how a model was trained, not when. If the date may matter one day, publish a hash of the proof together with the model.
- **The log is heavy.** It holds the full model every `checkpoint_every` steps, which is fine for small networks and too much for very large ones.
- **A mark can be trained away.** It tends to survive light retraining, pruning and rounding, but enough retraining removes it. Try the attacks you expect on your own model.
- **The tests are small.** They cover image classifiers, language models and fine-tunes, all at toy size. Try it on your own task before you rely on it.

Found a way to fool the verifier? Please [open an issue](https://github.com/ozgurural/SecurePoL-with-Watermarking/issues). That is what this repository is for.

## Papers

SecurePoL grew out of these papers, and its development continues here.

- O. Ural and K. Yoshigoe, **SecurePoL: Integration of Watermarking With Proof-of-Learning to Enhance Security Against Spoofing Attacks**, *IEEE Access*, vol. 13, 2025. [Open access](https://doi.org/10.1109/ACCESS.2025.3642198)
- O. Ural and K. Yoshigoe, **Enhancing Security of Proof-of-Learning Against Spoofing Attacks Using Feature-Based Model Watermarking**, *IEEE Access*, vol. 12, 2024. [Open access](https://doi.org/10.1109/ACCESS.2024.3489776)
- O. Ural, **Enhancing Proof-of-Learning Security Against Spoofing Attacks Using Model Watermarking**, Ph.D. dissertation, Embry-Riddle Aeronautical University, 2025. [Full text](https://commons.erau.edu/edt/905/)

If you use this code, please cite the first one:

```bibtex
@article{ural2025securepol,
  author  = {Ural, Ozgur and Yoshigoe, Kenji},
  title   = {SecurePoL: Integration of Watermarking With Proof-of-Learning to Enhance Security Against Spoofing Attacks},
  journal = {IEEE Access},
  year    = {2025},
  volume  = {13},
  pages   = {213067--213091},
  doi     = {10.1109/ACCESS.2025.3642198}
}
```

Proof-of-Learning was introduced by [Jia et al. (IEEE S&P 2021)](https://arxiv.org/abs/2103.05633).

## License

[MIT](LICENSE) for my own code. `spoof_cifar/` and `spoof_imagenet/` hold the published attack on Proof-of-Learning by [Zhang et al. (IEEE S&P 2022)](https://arxiv.org/abs/2108.09454), copied unchanged from [their repository](https://github.com/zju-abclab/Adversarial-examples-for-Proof-of-Learning) as something to test a defence against. That code remains theirs, and their repository states no license.
