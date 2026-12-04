"""Write the UNSIGNED authorization draft for publishing the 12 F4-02 checkpoints (CPU job, infra/modal/f4_02_publish.py).

    PYTHONPATH=src:. python research/f4/make_f4_02_publish_draft.py

``approver`` and ``signed_on`` are EMPTY: the job refuses the draft. Only the owner signs. Separate from make_authorizations.py so
the closed F4-00-R / F4-02 drafts are not regenerated."""

import json
from pathlib import Path

from infra.modal import f4_02_publish_plan as pub
from infra.modal.f3a_plan import OWNER

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    draft = {
        "action": pub.ACTION,
        "owner": OWNER,
        "approver": "",
        "signed_on": "",
        "repo": pub.REPO,
        "tag": pub.TAG,
        "plan_sha256": pub.PLAN.digest(),
        "manifest_sha256": pub.manifest_digest(ROOT),
        "execution_sources": pub.execution_sources(ROOT),
        "checkpoints": pub.expected_checkpoints(ROOT),
        "protected_historical": pub.protected_f3a(ROOT),
        "expected_usd": round(pub.PLAN.expected_usd(), 4),
        "worst_case_usd": round(pub.PLAN.worst_case_usd(), 4),
    }
    out = ROOT / "research/f4/f4-02-publish-authorization.draft.json"
    out.write_text(json.dumps(draft, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(out, draft["manifest_sha256"], draft["expected_usd"], draft["worst_case_usd"])


if __name__ == "__main__":
    main()
