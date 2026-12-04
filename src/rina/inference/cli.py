# ruff: noqa: E501
"""Interactive RiNA.

    python -m rina.inference.cli repl                      # interactive continuation REPL (streams tokens)
    python -m rina.inference.cli generate "prompt" [--temperature 0.8 --seed 1 --max-new-tokens 128]
    python -m rina.inference.cli score "text"              # bits/byte + hardest tokens
    python -m rina.inference.cli top "prompt" [-k 10]      # next-token distribution
    python -m rina.inference.cli serve [--port 8765]       # local web UI, bound to 127.0.0.1 only

RiNA Genesis is a base language model (no instruction tuning, no chat format): it CONTINUES text. The default checkpoint is
the one selected by research/first-intelligence/selection.json; ``--checkpoint`` overrides it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rina.inference.runtime import GenerationConfig, Rina, config_to_dict

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
TOKENIZER = "data/f3/tokenizer-bpe8192"
HUB = Path("data/f3/checkpoints-hub/49f2485926f5")
SELECTION = Path("research/first-intelligence/selection.json")
FALLBACK = "f3a-20261210/f1-s20261212"


def default_checkpoint() -> tuple[Path, str | None]:
    if SELECTION.exists():
        sel = json.loads(SELECTION.read_text()).get("selection", {})
        if "chosen" in sel:
            return HUB / sel["chosen"] / "checkpoint.pt", sel["chosen_sha256"]
    return HUB / FALLBACK / "checkpoint.pt", None


def load(args) -> Rina:
    path, sha = (Path(args.checkpoint), None) if args.checkpoint else default_checkpoint()
    if not path.exists():
        raise SystemExit(
            f"{path} missing: run `python scripts/rina_checkpoints.py pull` first (see research/first-intelligence/README.md)"
        )
    return Rina.from_paths(path, args.tokenizer, args.snapshot, expected_sha256=sha)


def gen_config(args, **over) -> GenerationConfig:
    base = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
    }
    return GenerationConfig(**(base | over))


def stream_print(rina: Rina, prompt: str, cfg: GenerationConfig) -> dict:
    last = {}
    for ev in rina.stream(prompt, cfg):
        if ev.get("done"):
            last = ev
        else:
            sys.stdout.write(ev["text"])
            sys.stdout.flush()
    sys.stdout.write("\n")
    return last


REPL_HELP = """commands:  /t <temp>  /p <top_p>  /k <top_k>  /r <rep_penalty>  /n <max_tokens>  /seed <n>
           /score <text>   /top <prompt>   /route <prompt>   /config   /info   /quit
anything else is a prompt; RiNA continues it. End a line with \\ to enter several lines."""


def repl(rina: Rina, args) -> None:
    over: dict = {}
    print(f"RiNA Genesis · {rina.info['checkpoint']} · step {rina.info['step']} · {rina.info['parameters']:,} params")
    print("base model: it continues text, it does not follow instructions.\n" + REPL_HELP)
    keys = {"/t": ("temperature", float), "/p": ("top_p", float), "/k": ("top_k", int), "/r": ("repetition_penalty", float),
            "/n": ("max_new_tokens", int), "/seed": ("seed", int)}  # fmt: skip
    while True:
        try:
            line = input("\n> ")
            while line.endswith("\\"):
                line = line[:-1] + "\n" + input("… ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        cmd, _, rest = line.partition(" ")
        try:
            if cmd in ("/quit", "/q"):
                return
            if cmd in keys:
                name, cast = keys[cmd]
                over[name] = cast(rest)
                gen_config(args, **over)  # validate
                print(f"{name} = {over[name]}")
            elif cmd == "/config":
                print(json.dumps(config_to_dict(gen_config(args, **over))))
            elif cmd == "/info":
                print(json.dumps(rina.describe(), indent=1))
            elif cmd == "/score":
                s = rina.score(rest)
                worst = sorted(s["per_token"], key=lambda x: -x["nll"])[:8]
                print(f"bits/byte {s['bits_per_byte']:.3f}  ce {s['ce']:.3f}  tokens {s['tokens']}")
                print("hardest:", ", ".join(f"{w['piece']!r}:{w['nll']:.1f}" for w in worst))
            elif cmd == "/top":
                for row in rina.top_next(rest):
                    print(f"{row['p']:.3f}  {row['piece']!r}")
            elif cmd == "/route":
                print(json.dumps(rina.routing(rest)))
            elif line.strip():
                sys.stdout.write(line)
                stream_print(rina, line, gen_config(args, **over))
        except ValueError as e:
            print(f"error: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["repl", "generate", "score", "top", "serve"])
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--checkpoint")
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--snapshot", default=SNAPSHOT_ID)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    rina = load(args)
    if args.command == "repl":
        repl(rina, args)
    elif args.command == "generate":
        sys.stdout.write(args.text)
        done = stream_print(rina, args.text, gen_config(args))
        print(json.dumps({k: done[k] for k in ("new_tokens", "mean_logp", "stop_reason")}), file=sys.stderr)
    elif args.command == "score":
        print(json.dumps(rina.score(args.text), indent=1))
    elif args.command == "top":
        print(json.dumps(rina.top_next(args.text, args.k), indent=1))
    else:
        from rina.inference.server import serve

        serve(rina, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
