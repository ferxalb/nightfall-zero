"""Write the unsigned, exact-source Genesis 27M profile authorization draft."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infra.modal.genesis27m_plan import draft


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/genesis-27m/authorization.draft.json"),
    )
    args = parser.parse_args()
    path = args.output
    if path.exists():
        raise FileExistsError(f"authorization drafts are not overwritten: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(draft(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "draft": str(path),
                "signed": False,
                "maximum_modal_cost_usd": "0.90",
                "combined_profile_maximum_cost_usd": "1.05",
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
