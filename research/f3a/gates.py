"""F3-A data-side pre-launch gates (CPU, no torch, no cloud). Writes research/f3a/gates/{data-gates,accounting}.json.

    python research/f3a/gates.py --snapshot <dir> --tokenizer <dir> [--no-accounting]

Reads only the train and validation splits for packing; the owner/rights/hash gates read the evidence files and the snapshot
metadata. The TEST split text is never tokenized or packed. Nothing is written when a gate fails (exit 1).
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import pyarrow.parquet as pq  # noqa: E402

from rina.data.learning import fast  # noqa: E402
from rina.data.learning.packing import pack  # noqa: E402
from rina.data.learning.tokenizer import Tokenizer  # noqa: E402
from rina.data.provenance.hetero_rule import HeteroFamilyRule  # noqa: E402
from rina.data.snapshots import verify_snapshot  # noqa: E402

EV = ROOT / "research/f3/corpus-20261203"
OUT = ROOT / "research/f3a/gates"
SEEDS = (20261210, 20261211, 20261212)
SNAPSHOT = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
CAP = 0.40


def sha_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def owner_gate(snapshot_rows):
    """Signed rules, decision logs and evidence manifests: hashes, signer, scope, and what was (not) attested."""
    sources, problems = {}, []
    ids_in_snapshot = {}
    for r in snapshot_rows:
        ids_in_snapshot.setdefault(r["source_id"], set()).add(r["document_id"])
    for rule_path in sorted((EV / "admission/signed").glob("*.rule.json")):
        src = rule_path.name.removesuffix(".rule.json")
        rule = HeteroFamilyRule.model_validate_json(rule_path.read_text(encoding="utf-8"))
        log_path = EV / "review" / src / "decisions.jsonl"
        manifest_path = EV / "admission/signed" / f"{src}.evidence-manifest.jsonl"
        decisions = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
        manifest_ids = {json.loads(x)["document_id"] for x in manifest_path.read_text(encoding="utf-8").splitlines()}
        evidence = [set(d["evidence"]) for d in decisions]
        attested = [
            d
            for d in decisions
            if any(
                e.startswith("checklist_attestation:") and e != "checklist_attestation:not_supplied"
                for e in d["evidence"]
            )
        ]
        entry = {
            "rule_id": rule.rule_id,
            "signer": rule.signer,
            "signed_on": rule.signed_on,
            "decision_log_sha256_matches": sha_file(log_path) == rule.decision_log_sha256,
            "evidence_manifest_sha256_matches": sha_file(manifest_path) == rule.evidence_manifest_sha256,
            "decisions": len(decisions),
            "all_approve": all(d["decision"] == "approve" for d in decisions),
            "reviewer_equals_signer": {d["reviewer"] for d in decisions} == {rule.signer},
            "scope_united_states_only_in_every_decision": all("scope:united_states_only" in e for e in evidence),
            "basis_states_united_states_only": "United States only" in rule.not_synthetic_basis,
            "blanket_owner_statement_in_every_decision": all(
                any(x.startswith("owner_statement:") for x in e) for e in evidence
            ),
            "checklist_attestation_not_supplied": sum("checklist_attestation:not_supplied" in e for e in evidence),
            "individual_checklist_attestations": len(attested),
            "snapshot_documents": len(ids_in_snapshot.get(src, ())),
            "snapshot_documents_missing_from_signed_manifest": len(ids_in_snapshot.get(src, set()) - manifest_ids),
            "sample_ids_all_decided": set(rule.sample_document_ids) <= {d["document_id"] for d in decisions},
            "allowed_license_ids": list(rule.allowed_license_ids),
        }
        for key in (
            "decision_log_sha256_matches", "evidence_manifest_sha256_matches", "all_approve", "reviewer_equals_signer",
            "scope_united_states_only_in_every_decision", "basis_states_united_states_only",
            "blanket_owner_statement_in_every_decision", "sample_ids_all_decided",
        ):  # fmt: skip
            if not entry[key]:
                problems.append(f"{src}: {key}")
        if entry["snapshot_documents_missing_from_signed_manifest"] or entry["individual_checklist_attestations"]:
            problems.append(f"{src}: manifest coverage or unexpected attestation count")
        sources[src] = entry
    return {
        "sources": sources,
        "approval_kind": "blanket owner statement (in conversation, 2026-12-03); NOT an item-level checklist attestation",
        "individual_checklist_attestations_total": sum(
            e["individual_checklist_attestations"] for e in sources.values()
        ),
        "decisions_total": sum(e["decisions"] for e in sources.values()),
        "problems": problems,
    }


def rights_gate(snapshot_rows, owner):
    problems = []
    allowed = {s: set(e["allowed_license_ids"]) for s, e in owner["sources"].items()}
    outside = [r["document_id"] for r in snapshot_rows if r["license_id"] not in allowed.get(r["source_id"], set())]
    if outside:
        problems.append(f"{len(outside)} documents carry a license outside their signed rule")
    return {
        "scope": "United States only (owner statement and every signed rule); non-US rights are not established",
        "licenses": dict(sorted(Counter(r["license_id"] for r in snapshot_rows).items())),
        "synthetic_status": dict(sorted(Counter(r["synthetic_status"] for r in snapshot_rows).items())),
        "approval_status": dict(sorted(Counter(r["approval_status"] for r in snapshot_rows).items())),
        "languages": dict(sorted(Counter(r["language"] for r in snapshot_rows).items())),
        "documents_outside_signed_license_set": len(outside),
        "authorship_note": "synthetic_status stays 'unknown' per record; the basis is the 2022-11-30 date convention plus the owner's review, not proof",
        "problems": problems,
    }


def composition_gate(snapshot_rows, tokenizer):
    problems, bytes_by, tokens_by = [], Counter(), Counter()
    for r in snapshot_rows:
        if r["split"] != "train":
            continue
        for key in (("source", r["source_id"]), ("domain", r["domain"])):
            bytes_by[key] += len(r["text"].encode("utf-8"))
            tokens_by[key] += len(tokenizer.encode(r["text"]))
    total_b = sum(v for (k, _), v in bytes_by.items() if k == "source")
    total_t = sum(v for (k, _), v in tokens_by.items() if k == "source")
    shares = {
        f"{k}:{n}": {
            "bytes": v,
            "byte_share": v / total_b,
            "tokens": tokens_by[(k, n)],
            "token_share": tokens_by[(k, n)] / total_t,
        }
        for (k, n), v in sorted(bytes_by.items())
    }
    worst = max(s["byte_share"] for s in shares.values())
    if worst > CAP:
        problems.append(f"a source/domain exceeds {CAP:.0%} of training bytes ({worst:.4f})")
    return {
        "rule": "G0: at most 40 % of TRAIN UTF-8 bytes from any single source or domain (gate = bytes; tokens reported separately)",
        "train_bytes": total_b,
        "train_tokens": total_t,
        "max_byte_share": worst,
        "max_token_share": max(s["token_share"] for s in shares.values()),
        "token_share_exceeds_40pct_convention": any(s["token_share"] > CAP for s in shares.values()),
        "shares": shares,
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--no-accounting", action="store_true")
    a = ap.parse_args()
    snapshot, tokenizer_dir = a.snapshot, a.tokenizer
    problems = []
    # ---- hashes ------------------------------------------------------------------------------------------------
    committed = json.loads((EV / "frozen/tokenizer-manifest.json").read_text())
    hashes = {
        "snapshot_id": snapshot.name,
        "snapshot_manifest_sha256": sha_file(snapshot / "manifest.json"),
        "snapshot_parquet_sha256": sha_file(snapshot / "corpus.parquet"),
        "tokenizer_manifest_sha256": sha_file(tokenizer_dir / "manifest.json"),
        "tokenizer_model_sha256": sha_file(tokenizer_dir / "tokenizer.model"),
        "verify_snapshot_problems": verify_snapshot(snapshot),
    }
    if snapshot.name != SNAPSHOT or hashes["verify_snapshot_problems"]:
        problems.append("snapshot id or verification")
    if hashes["snapshot_manifest_sha256"] != committed["snapshot_manifest_sha256"]:
        problems.append("snapshot manifest hash differs from the committed tokenizer manifest binding")
    if hashes["tokenizer_model_sha256"] != committed["model_sha256"]:
        problems.append("tokenizer model hash differs from the committed manifest")
    rows = pq.read_table(snapshot / "corpus.parquet").to_pylist()
    if len(rows) != 1162:
        problems.append("document count")
    owner = owner_gate(rows)
    rights = rights_gate(rows, owner)
    tok = Tokenizer(tokenizer_dir, snapshot)
    comp = composition_gate(rows, tok)
    problems += owner["problems"] + rights["problems"] + comp["problems"]
    gates = {"hashes": hashes, "owner_admission": owner, "rights_scope": rights, "composition_train": comp}
    # ---- packing validation and exact accounting ---------------------------------------------------------------
    if not a.no_accounting:
        train, validation = fast.verified_rows(snapshot, "train"), fast.verified_rows(snapshot, "validation")
        ctok = fast.CachedTokenizer(tok)
        domains = fast.domain_map([*train, *validation])
        unique = sum(len(ctok.encode(d["text"])) - 1 for d in train)
        committed_pack = json.loads((EV / "frozen/packing-determinism.json").read_text())
        val_rows = list(pack(validation, ctok, 512))
        probe = fast.probe_documents(train, 20261202)
        probe_rows = list(pack(probe, ctok, 512, 20261202, 0))
        det = {}
        for seed in SEEDS:
            first, second = list(pack(train, ctok, 512, seed, 0)), list(pack(train, ctok, 512, seed, 0))
            det[str(seed)] = {
                "same_seed_identical": fast.packing_digest(first) == fast.packing_digest(second),
                "rows": len(first),
                "supervised": sum(p.supervised_tokens for p in first),
                "target_bytes": sum(p.target_bytes for p in first),
            }
        digests = {s: fast.packing_digest(list(pack(train, ctok, 512, int(s), 0))) for s in det}
        if len(set(digests.values())) != len(digests):
            problems.append("different seeds did not give different packings")
        for s, d in det.items():
            if (
                not d["same_seed_identical"]
                or d["supervised"] != unique
                or d["target_bytes"] != committed_pack["train"]["target_bytes"]
            ):
                problems.append(f"packing invariants seed {s}")
        if unique != committed_pack["train"]["supervised_positions"]:
            problems.append("unique supervised positions differ from the committed G4 evidence")
        val_pos = sum(p.supervised_tokens for p in val_rows)
        if (
            val_pos != committed_pack["validation"]["supervised_positions"]
            or len(val_rows) != committed_pack["validation"]["rows"]
        ):
            problems.append("validation packing differs from the committed G4 evidence")
        by_seed = {}
        for seed in SEEDS:
            acc = fast.simulate_updates(train, ctok, 512, seed, 64, 1000, domains)
            by_seed[str(seed)] = {k: v for k, v in acc.items() if k != "epochs"} | {
                "epochs": [{k: v for k, v in e.items() if k != "digest"} for e in acc["epochs"]]
            }
        from infra.modal import f3a_plan

        budget = f3a_plan.budget_report(val_pos, sum(p.supervised_tokens for p in probe_rows))
        gates["packing"] = {
            "unique_train_supervised_positions": unique,
            "committed_g4_unique_positions": committed_pack["train"]["supervised_positions"],
            "validation_rows": len(val_rows),
            "validation_supervised_positions": val_pos,
            "validation_target_bytes": sum(p.target_bytes for p in val_rows),
            "probe_documents": [d["document_id"] for d in probe],
            "probe_supervised_positions": sum(p.supervised_tokens for p in probe_rows),
            "determinism_by_seed": det,
            "epoch0_digest_by_seed": digests,
        }
        gates["budget"] = budget
        if not problems:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "accounting.json").write_text(
                json.dumps(
                    {"snapshot": snapshot.name, "batch_size": 64, "updates": 1000, "by_seed": by_seed},
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
    gates["problems"] = problems
    if not problems:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "data-gates.json").write_text(json.dumps(gates, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "problems": problems,
                "max_byte_share": comp["max_byte_share"],
                "max_token_share": comp["max_token_share"],
            },
            indent=2,
        )
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
