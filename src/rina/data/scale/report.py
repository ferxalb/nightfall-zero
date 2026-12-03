"""Aggregate corpus statistics that keep acquired / quarantined / reviewed / admitted / frozen strictly apart."""

from __future__ import annotations

from collections import Counter, defaultdict

BYTES_PER_TOKEN_F2_LEGAL = (
    5.62  # derived from the F2 bigram evaluation (CE 5.1911 nats, 1.3321 bpb): legal text, small-fit BPE
)
BYTES_PER_TOKEN_LOW = (
    3.5  # conservative lower bound for mixed English prose at vocabulary 8192 (assumption, NOT measured here)
)
TARGET_SHARE = {"natural_sciences": 0.35, "english_foundations": 0.30, "programming": 0.20, "legal": 0.15}
F3_A_TOKENS = 4_000_000


def est_tokens(utf8_bytes: int) -> dict[str, int]:
    return {"low": int(utf8_bytes / BYTES_PER_TOKEN_F2_LEGAL), "high": int(utf8_bytes / BYTES_PER_TOKEN_LOW)}


def _dist(items) -> dict:
    return dict(sorted(Counter(items).items(), key=lambda kv: (-kv[1], kv[0])))


def summarize(rows: list[dict]) -> dict:
    out: dict = {"by_source": {}, "by_domain": {}}
    srcs = defaultdict(list)
    for c in rows:
        srcs[c["source_id"]].append(c)
    for sid, cs in sorted(srcs.items()):
        acq = [c for c in cs if c["stage"] == "acquired"]
        ok = [c for c in acq if c["review_eligible"]]
        rej_pre = [c for c in cs if c["stage"] != "acquired"]
        dup_free_bytes = sum(c["utf8_bytes"] for c in ok)
        out["by_source"][sid] = {
            "domain": cs[0]["domain"],
            "units_inspected": len(cs),
            "prefetch_rejected_no_text_downloaded": len(rej_pre),
            "prefetch_rejection_reasons": _dist(p.split("(")[0] for c in rej_pre for p in c["problems"]),
            "acquired_quarantined": len(acq),
            "acquired_raw_bytes_incl_metadata": sum(c["raw_bytes"] for c in cs),
            "acquired_text_utf8_bytes": sum(c["utf8_bytes"] for c in acq),
            "review_eligible_documents": len(ok),
            "review_eligible_utf8_bytes": dup_free_bytes,
            "review_eligible_words": sum(c["words"] for c in ok),
            "review_eligible_est_tokens": est_tokens(dup_free_bytes),
            "acquired_but_blocked": len(acq) - len(ok),
            "block_reasons": _dist(w.split("(")[0] for c in acq for w in c["rejection_reasons"]),
            "quality_flags_on_eligible": _dist(f.split("(")[0] for c in ok for f in c["quality_flags"]),
            "license_distribution_acquired": _dist(c["license_id"] for c in acq),
            "license_distribution_eligible": _dist(c["license_id"] for c in ok),
            "publication_year_acquired": _dist(
                str(c["publication_date"])[:4] if str(c["publication_date"])[:4].isdigit() else "unknown" for c in acq
            ),
            "distinct_authors_acquired": len({c["author"] for c in acq}),
            "families_acquired": len({c["family_id"] for c in acq}),
            "families_eligible": len({c["family_id"] for c in ok}),
            "provisional_split_docs": _dist(c["provisional_split"] for c in ok),
            "provisional_split_utf8_bytes": {
                s: sum(c["utf8_bytes"] for c in ok if c["provisional_split"] == s)
                for s in ("train", "validation", "test")
            },
        }
    for dom in sorted({c["domain"] for c in rows}):
        ok = [c for c in rows if c["domain"] == dom and c["stage"] == "acquired" and c["review_eligible"]]
        b = sum(c["utf8_bytes"] for c in ok)
        out["by_domain"][dom] = {
            "review_eligible_documents": len(ok),
            "review_eligible_utf8_bytes": b,
            "est_tokens": est_tokens(b),
        }
    tot_b = sum(d["review_eligible_utf8_bytes"] for d in out["by_domain"].values())
    for dom, d in out["by_domain"].items():
        d["share_of_eligible_bytes"] = round(d["review_eligible_utf8_bytes"] / tot_b, 4) if tot_b else 0.0
        d["provisional_target_share"] = TARGET_SHARE.get(dom)
        t = TARGET_SHARE.get(dom, 0) * F3_A_TOKENS
        d["f3a_domain_token_target"] = int(t)
        d["eligible_tokens_vs_target_low_high"] = [round(d["est_tokens"]["low"] / t, 2) if t else None, round(d["est_tokens"]["high"] / t, 2) if t else None]  # fmt: skip
    out["stage_counts"] = {
        "acquired_quarantined_documents": sum(1 for c in rows if c["stage"] == "acquired"),
        "review_eligible_documents_not_yet_reviewed": sum(1 for c in rows if c.get("review_eligible")),
        "human_reviewed_documents": 0,
        "admitted_documents": 0,
        "frozen_documents": 0,
        "approved_corpus_size": 0,
    }
    out["total_review_eligible_est_tokens"] = est_tokens(tot_b)
    out["token_estimate_basis"] = (
        f"UNMEASURED: utf8 bytes / {BYTES_PER_TOKEN_F2_LEGAL} (F2 legal-corpus bytes-per-token from the bigram evaluation) as the low token "
        f"count and / {BYTES_PER_TOKEN_LOW} (assumed conservative prose bound) as the high count. No tokenizer is fitted on quarantined data."
    )
    return out
