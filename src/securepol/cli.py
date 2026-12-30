"""The command line: securepol demo, train, resume, verify and detect."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .config import METRICS, load_config
from .demo import demo
from .proof import Run
from .training import resume, train
from .verification import detect, verify


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(prog="securepol", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("demo", help="see the idea at work: an owner, two copycats and two suspicious models")

    command = commands.add_parser("train", help="train a model, log the proof and embed the watermark")
    command.add_argument("config", help="YAML file with the settings, for example configs/quickstart.yaml")
    command.add_argument("--out", help="folder of the run (default: runs/<name of the config>)")
    command.add_argument("--key", help="secret for the watermark (default: a new random one)")
    _add_set(command)

    command = commands.add_parser("resume", help="carry on with a run that was cut off")
    command.add_argument("run", help="folder of the run")
    command.add_argument("--data-root", default="data", help="where the data set is stored")
    command.add_argument("--device", default="auto")
    command.add_argument("--base", help="the model the run started from, when it is a fine-tune")

    command = commands.add_parser("verify", help="replay the training record and look for the watermark")
    command.add_argument("run", help="folder of the run")
    command.add_argument("--config", help="the settings you expect; the proof is rejected when it declares others")
    command.add_argument("--private", help="the owner's private file (default: private/watermark.json in the run)")
    command.add_argument("--model", help="the weights under claim (default: model.pt in the run)")
    command.add_argument("--base", help="your copy of the model the run started from, when it is a fine-tune")
    command.add_argument("--top-q", type=int, help="intervals to replay per epoch, largest updates first; 0 for all")
    command.add_argument("--delta", nargs="+", metavar="METRIC=LIMIT", help=f"limits for {', '.join(METRICS)}")
    command.add_argument("--data-root", help="where your own copy of the data set is stored")
    command.add_argument("--device", default="auto")
    command.add_argument("--json", action="store_true", help="print the report as JSON")
    _add_set(command)

    command = commands.add_parser("detect", help="look for a run's watermark in another model")
    command.add_argument("weights", help="weights of the model to examine")
    command.add_argument("--run", required=True, help="folder of your run")
    command.add_argument("--private", help="your private file (default: private/watermark.json in the run)")
    command.add_argument("--base", help="the model your run started from, when it is a fine-tune")
    command.add_argument("--json", action="store_true", help="print the finding as JSON")

    options = parser.parse_args(arguments)
    try:
        return globals()[f"_{options.command}"](options)
    except (ValueError, OSError) as error:
        print(f"securepol: {error}", file=sys.stderr)
        return 2


def _add_set(command) -> None:
    command.add_argument(
        "--set", nargs="+", action="extend", default=[], metavar="NAME=VALUE", help="override single settings"
    )


def _demo(options) -> int:
    return 0 if demo() else 1


def _train(options) -> int:
    folder = options.out or Path("runs") / Path(options.config).stem
    config = load_config(options.config, options.set)
    train(config, folder, key=options.key)
    check = ["securepol", "verify", str(folder), "--config", options.config]
    check += ["--base", str(config["model"]["weights"])] if config["model"]["weights"] else []
    check += ["--set", *options.set] if options.set else []
    print(f"Check it: {shlex.join(check)}")
    return 0


def _resume(options) -> int:
    resume(options.run, options.data_root, options.device, options.base)
    return 0


def _verify(options) -> int:
    config = load_config(options.config, options.set) if options.config or options.set else None
    limits = {}
    if options.top_q is not None:
        limits["top_q"] = options.top_q
    if options.delta:
        limits["delta"] = load_config({"verification": {"delta": _limits(options.delta)}})["verification"]["delta"]
    report = verify(
        options.run,
        config=config,
        private=options.private,
        model=options.model,
        base=options.base,
        limits=limits,
        data_root=options.data_root,
        device=options.device,
        log=lambda line: print(line, file=sys.stderr),
    )
    print(json.dumps(report.as_dict(), indent=2) if options.json else report)
    try:
        report.save(Run(options.run).folder / "verification.json")
    except OSError as error:
        print(f"securepol: the report could not be saved ({error})", file=sys.stderr)
    return 0 if report.accepted else 1


def _detect(options) -> int:
    evidence = detect(options.weights, options.run, options.private, options.base)
    if options.json:
        print(json.dumps({"p_value": evidence.p_value, "finding": evidence.finding}, indent=2))
    else:
        print(f"{evidence.finding}. An unrelated model does this with p = {evidence.p_value:.1e}.")
    return 0


def _limits(pairs) -> dict:
    limits = {}
    for pair in pairs:
        metric, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"Write limits as metric=value, for example relative=0.1 (got {pair!r}).")
        limits[metric] = float(value)
    return limits


if __name__ == "__main__":
    sys.exit(main())
