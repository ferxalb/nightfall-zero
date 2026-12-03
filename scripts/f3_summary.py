"""Render research/f3/corpus-20261203/SUMMARY.md from stats.json (numbers are copied, never typed)."""

from __future__ import annotations

import json
from pathlib import Path

EV = Path("research/f3/corpus-20261203")


def fmt(n) -> str:
    return f"{n:,}" if isinstance(n, int) else str(n)


def main() -> int:
    s = json.loads((EV / "stats.json").read_text(encoding="utf-8"))
    sc = s["stage_counts"]
    out = ["# F3 corpus status (generated from stats.json; metadata only, no text)\n"]
    out.append("## Stage counts (these five states are never merged)\n")
    out.append("| state | documents |\n|---|---|")
    for k, label in (
        ("acquired_quarantined_documents", "acquired (all in quarantine)"),
        ("review_eligible_documents_not_yet_reviewed", "of which review-eligible (no automatic problem; NOT reviewed)"),
        ("human_reviewed_documents", "human-reviewed"),
        ("admitted_documents", "admitted"),
        ("frozen_documents", "frozen in a snapshot"),
    ):
        out.append(f"| {label} | {fmt(sc[k])} |")
    out.append(f"\nApproved corpus size: **{sc['approved_corpus_size']}**.\n")
    out.append("## Per source\n")
    out.append(
        "| source | domain | inspected | pre-fetch rejected (no text downloaded) | acquired | review-eligible | eligible UTF-8 MB | est. tokens (low–high) | families | authors |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for sid, v in s["by_source"].items():
        t = v["review_eligible_est_tokens"]
        out.append(
            f"| {sid} | {v['domain']} | {v['units_inspected']} | {v['prefetch_rejected_no_text_downloaded']} | {v['acquired_quarantined']} | "
            f"{v['review_eligible_documents']} | {v['review_eligible_utf8_bytes'] / 1e6:.2f} | {fmt(t['low'])}–{fmt(t['high'])} | "
            f"{v['families_eligible']} | {v['distinct_authors_acquired']} |"
        )
    out.append("\n## Domain composition of review-eligible text (F3-A provisional targets 35/30/20/15 %)\n")
    out.append(
        "| domain | docs | UTF-8 MB | share | target share | est. tokens low–high | F3-A domain token target | eligible/target (low–high) |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for d, v in s["by_domain"].items():
        r = v["eligible_tokens_vs_target_low_high"]
        out.append(
            f"| {d} | {v['review_eligible_documents']} | {v['review_eligible_utf8_bytes'] / 1e6:.2f} | {v['share_of_eligible_bytes']:.3f} | "
            f"{v['provisional_target_share']} | {fmt(v['est_tokens']['low'])}–{fmt(v['est_tokens']['high'])} | {fmt(v['f3a_domain_token_target'])} | {r[0]}–{r[1]} |"
        )
    t = s["total_review_eligible_est_tokens"]
    out.append(
        f"\nTotal review-eligible estimate: {fmt(t['low'])}–{fmt(t['high'])} tokens. {s['token_estimate_basis']}\n"
    )
    out.append("## Why documents are blocked (acquired but not review-eligible) and pre-fetch rejections\n")
    for sid, v in s["by_source"].items():
        out.append(
            f"* **{sid}** pre-fetch: {json.dumps(v['prefetch_rejection_reasons'])}; blocked after acquisition: {json.dumps(v['block_reasons'])}"
        )
    out.append("\n## Licenses and years\n")
    for sid, v in s["by_source"].items():
        out.append(
            f"* **{sid}** licenses (eligible): {json.dumps(v['license_distribution_eligible'])}; publication year (acquired): {json.dumps(v['publication_year_acquired'])}"
        )
    out.append("\n## Acquisition (from the write-once logs; quarantine = transport-level refusals, not review)\n")
    out.append("| source | requests logged | distinct raw files | raw bytes (distinct) | transport-quarantined |")
    out.append("|---|---|---|---|---|")
    logs = EV / "acquisition-logs"
    for p in sorted(logs.glob("*.jsonl")) if logs.exists() else []:
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        uniq = {r["sha256"]: r["size"] for r in rows}
        out.append(
            f"| {p.stem} | {len(rows)} | {len(uniq)} | {sum(uniq.values()):,} | {sum(r['status'] != 'archived' for r in rows)} |"
        )
    nd = s["processing"]["near_duplicate"]
    out.append("\n## Deduplication\n")
    out.append(
        f"Exact/normalised duplicates and near-duplicates are in the block reasons above. Near-duplicate: threshold {nd['threshold']}, MinHash {nd['lsh'][0]} perms / {nd['lsh'][1]} bands, "
        f"{nd['candidate_pairs_verified']} LSH candidate pairs verified exactly, **{nd['verified_pairs']} verified pairs**, {nd['oversize_buckets_skipped']} oversize buckets skipped."
    )
    rec = s.get("near_duplicate_recall")
    if rec:
        out.append(
            f"\nRecall vs the exact quadratic reference on a bounded sample ({rec['natural_documents']} real documents + {rec['test_only_variants']} test-only perturbed variants):\n"
        )
        out.append(
            "| threshold | exact pairs | 16x8 recall | 16x8 false | 32x4 recall | 32x4 false | 32x4 candidates |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for th, row in rec["by_threshold"].items():
            a, b = row["bands16x8"], row["bands32x4"]
            out.append(
                f"| {th} | {row['exact_pairs']} | {a['recall']:.3f} | {a['false_pairs']} | {b['recall']:.3f} | {b['false_pairs']} | {b['candidates_verified']} |"
            )
    fg = s["processing"]["family_grouping"]
    out.append(
        f"\nFamily grouping (documents that share a split): union of exact family keys (article / work / page / bill) and verified pairs with shingle Jaccard >= {fg['jaccard_threshold']}: "
        f"{fg['verified_pairs']} pairs from {fg['candidate_pairs_verified']} LSH candidates; family-size distribution (size: families) {json.dumps(fg['family_size_distribution'])}."
    )
    lk = s["processing"]["leakage"]
    out.append(
        f"\nHeld-out leakage (13-gram sharing of provisional validation/test documents with train; boilerplate = gram in >= {lk['boilerplate_df_threshold']} documents; material = >= {lk['material_specific_threshold']:.0%} of the document's grams specific-shared with train): "
        f"{lk['over_5pct_total_overlap']} of {lk['heldout_documents']} held-out documents exceed 5 % total overlap; resolution rounds {json.dumps(lk['rounds'])}; family links added to isolate material leakage: {len(lk['family_links_added'])}; "
        f"after resolution max total overlap {lk['max_total_overlap']:.3f}, max specific overlap {lk['max_specific_overlap']:.3f}. Benchmark contamination: {s['processing']['benchmark_contamination']}\n"
    )
    out.append("## Provisional splits (family- and source-aware, by character share; NOT frozen)\n")
    for sid, v in s["by_source"].items():
        out.append(
            f"* **{sid}**: docs {json.dumps(v['provisional_split_docs'])}; UTF-8 bytes {json.dumps(v['provisional_split_utf8_bytes'])}"
        )
    rv = EV / "review"
    out.append("\n## Review packets (built; zero decisions recorded)\n")
    for p in sorted(rv.glob("*/sample.jsonl")) if rv.exists() else []:
        n = len(p.read_text().splitlines())
        out.append(
            f"* `{p.parent.name}`: {n} documents sampled (stratified, deterministic); decisions recorded: {len(list((p.parent).glob('decisions.jsonl')))} files"
        )
    (EV / "SUMMARY.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print((EV / "SUMMARY.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
