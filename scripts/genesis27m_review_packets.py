"""Build metadata-only human-review admission packets for quarantined Genesis 27M candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PACKETS = (
    {
        "id": "oasst1",
        "title": "OpenAssistant OASST1 (Stage B dialogue / Stage C pairs)",
        "audit_file": Path("research/genesis-27m/source-candidate-audit.json"),
        "audit_key": "oasst1",
        "license": "Apache-2.0",
        "gates": [
            "Confirm Apache-2.0 redistribution compliance and exclusion of user_id fields",
            "Spot-check English human-only (synthetic=false) branches and regex-excluded contact hits",
            "Sign ReviewDecision and freeze conversation snapshot + conversation-manifest.json sidecar",
        ],
    },
    {
        "id": "dolly15k",
        "title": "Databricks Dolly 15K (Stage C human-authored instruction tuning)",
        "audit_file": Path("research/genesis-27m/source-candidate-audit.json"),
        "audit_key": "dolly15k",
        "license": "CC-BY-SA-3.0",
        "gates": [
            "Confirm CC-BY-SA-3.0 attribution and share-alike policy for Stage C weights/outputs",
            "Confirm exclusion of 4,467 copied-context rows lacking Wikipedia page IDs (10,526 no-context pairs)",
            "Sign ReviewDecision and freeze instruction snapshot + conversation-manifest.json sidecar",
        ],
    },
    {
        "id": "standard-ebooks",
        "title": "Standard Ebooks (16 public-domain literary works for Stage A)",
        "audit_file": Path("research/genesis-27m/standard-ebooks-candidate-audit-20261205.json"),
        "audit_key": None,
        "license": "US Public Domain + CC0-1.0 / edition review",
        "gates": [
            "Verify per-work US public-domain publication year and translator rights where flagged",
            "Resolve the 3 works with third-party 'courtesy of' markers (admit or quarantine)",
            "Sign ReviewDecision and freeze into incremental Stage A snapshot",
        ],
    },
    {
        "id": "common-pile",
        "title": "Common Pile Filtered Subsets (PressBooks, LibreTexts, Public Domain Review)",
        "audit_file": Path("research/genesis-27m/common-pile-candidate-audit-20261205.json"),
        "audit_key": None,
        "license": "CC-BY-4.0 / CC-BY-SA-4.0 (per-record verified)",
        "gates": [
            "Verify per-source CC-BY-4.0 / CC-BY-SA-4.0 attribution and exclude any unresolved works",
            "Run cross-source near-deduplication and 13-gram benchmark contamination check against frozen v1+A1",
            "Sign ReviewDecision and freeze into incremental Stage A snapshot",
        ],
    },
)


def build_packets(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for spec in PACKETS:
        audit_path = spec["audit_file"]
        if not audit_path.is_file():
            continue
        raw = json.loads(audit_path.read_text(encoding="utf-8"))
        section = raw[spec["audit_key"]] if spec["audit_key"] else raw
        packet = {
            "schema": "rina-genesis27m-review-packet-v1",
            "packet_id": spec["id"],
            "title": spec["title"],
            "license": spec["license"],
            "audit_source": str(audit_path),
            "audit_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            "decision": "PENDING_OWNER_REVIEW",
            "reviewer": "",
            "reviewed_on": "",
            "required_gates": spec["gates"],
            "summary": section,
        }
        dest = out_dir / f"{spec['id']}.json"
        dest.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index.append({"packet_id": spec["id"], "path": str(dest), "decision": packet["decision"]})
    manifest = {"schema": "rina-genesis27m-review-packets-index-v1", "packets": index}
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("research/genesis-27m/review-packets"))
    args = parser.parse_args()
    print(json.dumps(build_packets(args.output_dir), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
