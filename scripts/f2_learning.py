"""Explicit F2 entry points; none acquire, approve or install anything."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit-tokenizer")
    fit.add_argument("snapshot", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--algorithm", choices=["bpe", "unigram"], required=True)
    measure = commands.add_parser("measure-tokenizer")
    measure.add_argument("snapshot", type=Path)
    measure.add_argument("tokenizer", type=Path)
    measure.add_argument("--split", choices=["train", "validation"], required=True)
    train = commands.add_parser("train")
    for key in ("config", "snapshot", "tokenizer", "output", "authorization"):
        train.add_argument("--" + key, type=Path, required=True)
    train.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.command == "fit-tokenizer":
        from rina.data.learning.tokenizer import fit
        fit(args.snapshot, args.output, args.algorithm)
    elif args.command == "measure-tokenizer":
        from rina.data.learning.tokenizer import measure
        print(json.dumps(measure(args.snapshot, args.tokenizer, args.split), indent=2))
    else:
        from rina.training.engine import run
        run(args.config, args.snapshot, args.tokenizer, args.output, args.authorization, args.resume)


if __name__ == "__main__":
    main()
