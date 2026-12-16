"""Bounded engineering commands and explicitly admitted, frozen formal campaigns."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Freeze a local official raw file")
    prepare.add_argument("--dataset", choices=["spambase", "magic"], required=True)
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="Bounded single-study engineering smoke")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--arm", choices=["random", "tpe", "tpe-median"], default="random")
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--seconds", type=float, default=80)
    run.add_argument("--max-trials", type=int, default=12)
    run.add_argument("--epochs", type=int, default=30)
    report = commands.add_parser("report", help="Rebuild derived artifacts from raw evidence")
    report.add_argument("directory", type=Path)
    calibration = commands.add_parser("calibrate", help="One bounded CPU feasibility campaign")
    calibration.add_argument("--spambase", type=Path, required=True)
    calibration.add_argument("--magic", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    formal = commands.add_parser(
        "formal-prepare", help="Freeze 60-study definition; does not train"
    )
    formal.add_argument("--spambase", type=Path, required=True)
    formal.add_argument("--magic", type=Path, required=True)
    formal.add_argument("--output", type=Path, required=True)
    execute = commands.add_parser(
        "formal-execute", help="One attempt; requires fresh resource clearance"
    )
    execute.add_argument("directory", type=Path)
    execute.add_argument("--clearance", type=Path, required=True)
    formal_report = commands.add_parser(
        "formal-report", help="Read-only derivation from retained runs"
    )
    formal_report.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from .data import prepare_raw

            result = prepare_raw(args.dataset, args.raw, args.output)
        elif args.command == "run":
            from .runner import run_study

            result = run_study(
                args.bundle,
                args.output,
                args.arm,
                args.seed,
                args.seconds,
                args.max_trials,
                args.epochs,
            )
        elif args.command == "calibrate":
            from .calibration import calibrate

            result = calibrate({"spambase": args.spambase, "magic": args.magic}, args.output)
        elif args.command == "formal-prepare":
            from .campaign import prepare as prepare_campaign

            result = prepare_campaign({"spambase": args.spambase, "magic": args.magic}, args.output)
        elif args.command == "formal-execute":
            from .campaign import execute as execute_campaign

            result = execute_campaign(args.directory, json.loads(args.clearance.read_text()))
        elif args.command == "formal-report":
            from .formal_report import render

            result = render(args.directory)
        else:
            from .report import render_report

            result = render_report(args.directory)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
