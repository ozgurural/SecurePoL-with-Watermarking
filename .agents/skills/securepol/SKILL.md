---
name: securepol
description: Train a PyTorch model with a verifiable record of its training and an owner's watermark, check whether such a record holds up, or test whether a suspect model carries a watermark. Use for Proof-of-Learning, model provenance, proof of training, ownership disputes over model weights, or fine-tune lineage.
license: MIT
compatibility: Requires Python 3.11 or later and PyTorch. A GPU helps for anything larger than the quick start.
---

# SecurePoL

Run the commands from the root of the SecurePoL repository with `uv run`, or without it after `pip install -e .`.

## Verify a model someone hands you

1. Ask for the run folder with `proof/` and `model.pt`, and for the owner's private file if the run has a watermark.
2. Write down the training you expect as a YAML config, or take the matching one from `configs/`. Do not copy the settings
   out of the proof: the point is to compare them with yours.
3. Run `securepol verify RUN --config EXPECTED.yaml --private KEY.json --json`. Add `--base MODEL.pt` with your own copy of
   the base model when the run is a fine-tune.
4. Read `accepted` and every entry of `checks`. Report the failed checks in the words of their `detail`.

A rejected replay on other hardware than the run used is not proof of fraud: the first steps after a random start drift.
Repeat it on the kind of device named in `proof/proof.json` under `environment` before you conclude anything.

## Train with a record

1. Copy the config in `configs/` that is closest, and change the data, the model and the training.
2. Estimate the disk space first: the log holds a full checkpoint every `checkpoint_every` steps.
3. Run `securepol train CONFIG.yaml --out RUN`. If it is cut off, run `securepol resume RUN`.
4. Run `securepol verify RUN --config CONFIG.yaml` once on the same machine before anything is published.
5. Tell the owner to keep `RUN/private/` secret and to share only `RUN/proof/` and the model.

Your own network is `model.name: package.module:Class`, a PyTorch module that maps a batch of inputs to scores. Your own data
is `data.name: package.module:function`, which returns two `securepol.data.Examples`, for training and testing.

## Look for a watermark in a suspect model

Run `securepol detect SUSPECT.pt --run RUN --json`. `p_value` is the chance that an unrelated model scores as well. Call it
evidence below 1e-12 and nothing above that, since anyone can try many keys.

## What the result means

An accepted report says that the declared training reproduces the model and that the model carries the mark of the key the
log was made with. It does not say that the data was licensed, that the model is safe, or that the record cannot be forged by
someone who spends as much computation as the training did.
