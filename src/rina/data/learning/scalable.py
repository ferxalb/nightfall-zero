# ruff: noqa: E501
"""F3-B verified loader: the checks of ``fast.verified_rows`` with the scalable audit instead of the 5,000-document bound.

Identical content-address and provenance-manifest checks; the exact normalised-duplicate check and the near-duplicate audit run on the
whole snapshot through ``rina.data.scale.audit`` (validated against the quadratic reference before first use on a larger snapshot).
The audit result is memoised OUTSIDE the frozen snapshot directory (never write into a frozen snapshot), keyed by the snapshot id and the
audit parameters. Only train and validation are returned; the test split is never exposed to training code.
"""

from __future__ import annotations

import json
from pathlib import Path

from rina.data.learning.fast import _sha
from rina.data.scale.audit import audit_rows
from rina.data.scale.neardup import LSHConfig
from rina.data.snapshots import load_snapshot


def verified_rows_scalable(
    snapshot, split, *, audit_cache: Path | None = None, threshold: float = 0.8, cfg: LSHConfig | None = None
):
    if split not in {"train", "validation"}:
        raise ValueError("training code reads only the train and validation splits")
    all_rows = load_snapshot(snapshot).to_pylist()
    manifest = json.loads((Path(snapshot) / "manifest.json").read_text())
    ordered = sorted(all_rows, key=lambda r: r["document_id"])
    content = {
        "schema_version": manifest["schema_version"],
        "config": manifest["filtering_and_split_config"],
        "documents": [[r["document_id"], r["curated_sha256"], r["split"], r["family_id"]] for r in ordered],
    }
    if _sha(content) != Path(snapshot).name:
        raise ValueError("snapshot content-address mismatch")
    if _sha([{k: v for k, v in r.items() if k != "text"} for r in ordered]) != manifest["source_manifest_sha256"]:
        raise ValueError("snapshot provenance manifest mismatch")
    cfg = cfg or LSHConfig()
    key = f"{Path(snapshot).name}-t{threshold}-p{cfg.num_perm}b{cfg.bands}s{cfg.seed}.json"
    cached = Path(audit_cache) / key if audit_cache else None
    if cached is not None and cached.is_file():
        report = json.loads(cached.read_text())
    else:
        report = audit_rows(ordered, threshold, cfg)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    if not report["ok"]:
        raise ValueError(f"snapshot audit failed: {len(report['exact_cross_split_pairs'])} exact, {len(report['near_pairs_cross_split'])} near cross-split pairs")  # fmt: skip
    return [r for r in ordered if r["split"] == split]
