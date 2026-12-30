# SecurePoL for coding agents

SecurePoL trains a model, logs a Proof-of-Learning of the training, embeds the owner's watermark in the same run, and
verifies both. README.md explains the idea and the settings. This file holds what you need to work on the code.

## Commands

- `uv sync` installs the locked environment. On a machine without a GPU, run
  `uv venv && uv pip install --torch-backend=cpu -e . --group dev` and put `--no-sync` after every `uv run`.
- `uv run pytest` runs every test on the CPU in well under a minute. No test downloads data.
- `uv run ruff check && uv run ruff format` checks and formats the code.
- `uv run securepol demo` plays the idea through in seconds: an owner, two copycats and two suspicious models.
- `uv run securepol train configs/quickstart.yaml` and `uv run securepol verify runs/quickstart` take seconds.
  Add `--json` to `verify` or `detect` for output you can parse. `verify` exits with 0 for accepted, 1 for rejected
  and 2 for a wrong call.
- The other configs in `configs/` named after a scheme, and `baseline.yaml`, train ResNet-20 on CIFAR-10 for 100 epochs.
  They download 170 MB and write about 900 MB. Ask before you start one.

## Layout

| Path | Holds |
| --- | --- |
| `src/securepol/training.py` | `Trainer`, the one training loop. Training and replay both use it |
| `src/securepol/watermarks.py` | `Watermark` and the three schemes |
| `src/securepol/keystream.py` | `KeyStream`, the random numbers behind every secret and the order of the examples |
| `src/securepol/verification/` | `trajectory.py` checks the log and replays it, `watermark.py` checks ownership |
| `src/securepol/proof.py` | what a run writes: `proof/` is shared, `private/` is not |
| `src/securepol/config.py` | every setting and its default |
| `spoof_cifar/`, `spoof_imagenet/` | published attack code by Zhang et al. Leave it as it is |

## Rules

- Keep training and replay in `Trainer.run`. A second loop would drift away from the first, and honest runs would
  stop verifying.
- Treat everything in `proof/` as written by an attacker. Load it with `load_tensors`, import no code it names, and take
  limits from the verifier. The verifier exists for the case where the prover lies.
- Take momentum and random numbers from the replay of the interval before, never from the log.
  `tests/test_momentum_attack.py` shows how a forged momentum explains any path to a stolen model.
- Derive a scheme's secret from `KeyStream` only. A secret that is stored, or that depends on the trained model, can be
  fitted to a stolen model afterwards.
- Never change what `KeyStream` returns for a key. Watermarks that exist today depend on it, and
  `test_a_key_gives_the_same_secret_forever` guards it.
- Return the exact chance that an unrelated model passes as `Evidence.p_value`. The verifier compares it with
  `verification.alpha`, so an estimate that is too small lets forgers in.
- Give every new check two tests: one honest run that passes and one attack that fails.
- Report measured results with the config, seed and hardware that produced them. Write no accuracy, overhead or detection
  rate into the documentation that you did not measure or cannot cite.
