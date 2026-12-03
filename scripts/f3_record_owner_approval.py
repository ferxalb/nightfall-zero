"""Record the owner's explicit in-conversation approval and rule signature (2026-12-03), exactly as stated; nothing more.

Mirrors the F2 precedent (research/f2/execution-20261202/owner-chat-decisions.jsonl): the owner's own words are quoted, the
item-level checklist attestation is recorded as NOT supplied (no export file was provided), and the scope statement (United States
only) is stored. It writes decisions for the 177 sampled documents and for the 17 unsampled documents that carry heuristic quality
flags (the rule excludes those unless a human decided them), then fills the four human-only fields of each draft rule.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from rina.data.provenance.hetero_rule import HeteroFamilyRule
from rina.data.quality.checks import ReviewDecision
from rina.data.scale.admission import load_records

EV = Path("research/f3/corpus-20261203")
OWNER = "Fernando Albornoz (owner, explicit conversation approval)"
QUOTE = "I accepted, I review all and this model is based on USA for USA, made in USA. Not in others country's . I sign and approve all corpus"
BASIS = (
    "Owner statement of 2026-12-03: reviewed the corpus and approves it for a United States-only model. Authorship basis recorded: "
    "publication / edition-modified dates on or before 2022-11-30 (pre-generative-AI convention, not proof) plus the owner's review; "
    "no further proof of human authorship is asserted. Rights scope: United States only; non-US rights are not established."
)


def main() -> int:
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    recs, extras = load_records(EV)
    flagged = {d for d, e in extras.items() if e["quality_flags"] and not e["rejection_reasons"]}
    (EV / "admission" / "signed").mkdir(exist_ok=True)
    for src_dir in sorted((EV / "review").iterdir()):
        src = src_dir.name
        ids = [json.loads(x)["document_id"] for x in (src_dir / "sample.jsonl").read_text().splitlines()]
        ids += sorted(d for d in flagged if d.startswith(src + "--") and d not in ids)
        lines = []
        for d in ids:
            lines.append(
                ReviewDecision(
                    document_id=d, decision="approve", reviewer=OWNER, decided_at=now,
                    reason="Explicit owner blanket approval in conversation; item-level checklist entries were not exported or individually attested.",
                    evidence=[f"owner_statement:{QUOTE}", "scope:united_states_only", "checklist_attestation:not_supplied", "decision_import:owner_chat_not_interface_export"],
                ).model_dump_json()
            )  # fmt: skip
        log = ("\n".join(lines) + "\n").encode()
        (src_dir / "decisions.jsonl").write_bytes(log)
        draft = json.loads((EV / "admission" / f"{src}.rule.UNSIGNED.json").read_text())
        draft |= {
            "decision_log_sha256": hashlib.sha256(log).hexdigest(),
            "not_synthetic_basis": BASIS,
            "signer": OWNER,
            "signed_on": now[:10],
        }
        rule = HeteroFamilyRule.model_validate(draft)
        (EV / "admission" / "signed" / f"{src}.rule.json").write_text(
            json.dumps(json.loads(rule.model_dump_json()), indent=1, sort_keys=True) + "\n"
        )
        shutil.copy(EV / "admission" / f"{src}.evidence-manifest.jsonl", EV / "admission" / "signed")
        print(src, len(ids), "decisions; rule signed by owner statement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
