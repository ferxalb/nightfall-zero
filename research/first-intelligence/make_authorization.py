"""Write configs/fi/*.json and the UNSIGNED campaign authorization draft (research/first-intelligence/authorization.draft.json).

The owner signs a COPY (fills approver + signed_on), names it in research/first-intelligence/LAUNCH as {"campaign": "<path>"}, and
pushes: .github/workflows/fi.yml verifies it locally, then runs phase L and phase M. Re-run this script after any change to a bound
source; the draft then binds the new digests (an old signature stops matching, by design).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from infra.modal import fi_plan  # noqa: E402


def main() -> None:
    cdir = ROOT / fi_plan.CONFIG_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    for name, cfg in sorted(fi_plan.all_configs().items()):
        (cdir / f"{name}.json").write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    d = fi_plan.draft(ROOT)
    out = Path(__file__).parent / "authorization.draft.json"
    out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    (Path(__file__).parent / "budget.json").write_text(
        json.dumps(fi_plan.budget_report() | {"selection_rule": fi_plan.selection_rule()}, indent=1, sort_keys=True)
        + "\n"
    )
    try:
        fi_plan.require_approval(out, "ladder/F1-d256", ROOT)
        raise SystemExit("ERROR: the unsigned draft was accepted")
    except PermissionError as e:
        print(
            json.dumps(
                {
                    "draft": str(out.relative_to(ROOT)),
                    "unsigned_refused": str(e),
                    "worst_case_usd": d["worst_case_campaign_usd"],
                    "limit_usd": d["spend_limit_usd"],
                }
            )
        )


if __name__ == "__main__":
    main()
