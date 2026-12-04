# ruff: noqa: E501
"""Write the UNSIGNED F3-B1 authorization drafts (no cloud call). The owner fills ``approver``/``signed_on`` (and the later-known bindings) and commits the signed copy.

python scripts/f3b1_authorization_draft.py            # writes research/f3b1/{preflight-,}authorization.draft.json
python scripts/f3b1_authorization_draft.py --check    # exit 1 if the committed drafts are not current (CI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infra.modal import f3b1_plan as p  # noqa: E402

OUT = ROOT / "research/f3b1"


def drafts() -> dict[str, dict]:
    common = {"owner": p.OWNER, "approver": "", "signed_on": "", "tag": None, "snapshot_old": "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb", "snapshot_new": None, "snapshot_old_manifest_sha256": None, "snapshot_new_manifest_sha256": None, "tokenizer_manifest_sha256": None, "execution_sources": p.execution_sources(ROOT), "protocol": p.PROTOCOL}  # fmt: skip
    pre = {
        **common,
        "action": p.ACTION_PREFLIGHT,
        "spend_limit_usd": str(p.LIMIT_PREFLIGHT_USD),
        "plans": {"preflight": p.PLANS["preflight"].digest()},
        "budget": p.stage_totals(p.ACTION_PREFLIGHT),
    }
    train = {**common, "action": p.ACTION_TRAIN, "spend_limit_usd": str(p.LIMIT_TRAIN_USD), "plans": {k: p.PLANS[k].digest() for k in p.TRAIN_KEYS}, "budget": p.stage_totals(p.ACTION_TRAIN), "configs": None, "f3a_checkpoints": p.recorded_f3a(ROOT), "note": "configs = {name: sha256} of configs/f3b1/<tag>/ produced by the preflight; fill after it ran"}  # fmt: skip
    return {"preflight-authorization.draft.json": pre, "authorization.draft.json": train}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    stale = []
    for name, body in drafts().items():
        text = json.dumps(body, indent=2, sort_keys=True) + "\n"
        target = OUT / name
        if a.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            target.write_text(text, encoding="utf-8")
    if stale:
        print(
            "STALE drafts:", ", ".join(stale), "- regenerate with scripts/f3b1_authorization_draft.py", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
