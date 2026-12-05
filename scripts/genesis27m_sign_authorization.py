"""Sign an unsigned Genesis 27M Stage A/B/C authorization draft (owner-only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infra.modal.genesis27m_train import canonical_sha256, plan_payload, verify_training_approval


def sign_authorization(
    draft_path: Path,
    config_path: Path,
    *,
    approver: str,
    signed_on: str,
    owner_statement: str,
    output_path: Path,
) -> dict:
    if output_path.exists():
        raise FileExistsError(f"signed authorizations are append-only: {output_path}")
    auth = json.loads(draft_path.read_text(encoding="utf-8"))
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    stage = auth["stage"]
    signed = {
        **auth,
        "approver": approver,
        "signed_on": signed_on,
        "owner_statement": owner_statement,
    }
    signed["plan_sha256"] = canonical_sha256(plan_payload(stage, signed))
    verify_training_approval(stage, signed, cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(signed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return signed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--approver", required=True)
    parser.add_argument("--signed-on", required=True)
    parser.add_argument("--owner-statement", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    signed = sign_authorization(
        args.draft,
        args.config,
        approver=args.approver,
        signed_on=args.signed_on,
        owner_statement=args.owner_statement,
        output_path=args.output,
    )
    print(json.dumps({"signed": str(args.output), "stage": signed["stage"], "plan_sha256": signed["plan_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
