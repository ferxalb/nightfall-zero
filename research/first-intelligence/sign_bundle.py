# ruff: noqa: E501
"""Consolidated owner approval: A0-deep profiling (USD 1.00 limit) + F4-02 checkpoint publication, in ONE signing step,
plus the exact command for the corpus v2 tranche (which needs the owner's own review and words, so it is never scripted).

    PYTHONPATH=src:. python research/first-intelligence/sign_bundle.py draft            # anyone: regenerate + verify drafts
    PYTHONPATH=src:. python research/first-intelligence/sign_bundle.py sign --approver "<owner name>"   # OWNER ONLY

``sign`` regenerates the A0 draft at the current tree, checks that every draft still matches the bundle, writes the two signed
copies, verifies each with its OWN job's approval check (the same checks the workflows run), and writes the two LAUNCH files.
Committing and pushing those files starts `.github/workflows/a0-deep.yml` and `.github/workflows/f4-02-publish.yml`.
Nothing here starts the First Intelligence campaign (USD 12.00 proposed), which keeps its own signature.
Files written here are outside the digested source tree (infra/modal/checks.py), so signing does not change the A0 binding.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess  # noqa: S404
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from infra.modal import a0_deep_plan, checks  # noqa: E402
from infra.modal import f4_02_publish_plan as pub  # noqa: E402

HERE = Path(__file__).parent
A0_DRAFT = HERE / "a0/authorization-a0-deep.draft.json"
A0_SIGNED = HERE / "a0/authorization-a0-deep.signed.json"
A0_LAUNCH = HERE / "a0/LAUNCH"
F4_DRAFT = ROOT / "research/f4/f4-02-publish-authorization.draft.json"
F4_SIGNED = ROOT / "research/f4/f4-02-publish-authorization.signed.json"
F4_LAUNCH = ROOT / "research/f4/LAUNCH-F4-02-PUBLISH"
BUNDLE = HERE / "approval-bundle.draft.json"
# Corpus v2 tranche A (recommended): every programming source + narrative + PMC; GovInfo legal waits for the owner's scope
# decision (registered as <= 450 documents; the batch would bring it to 1,242) and the 2% legal target of the data policy.
CORPUS_TRANCHE_A = (
    "cpython-docs-v3-10-0", "django-docs-0db8bf3", "numpy-docs-557a752", "postgresql-docs-d74a366", "python-devguide-7dcba58",
    "python-peps-02d07ca", "rust-book-72b2348", "rust-reference-b17be54", "standard-ebooks-github", "pmc-oa-cloud",
)  # fmt: skip


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regen_a0() -> None:
    subprocess.run(  # noqa: S603
        [sys.executable, str(HERE / "a0/make_draft.py")],
        check=True,
        cwd=ROOT,
        env={"PYTHONPATH": f"{ROOT / 'src'}:{ROOT}", "PATH": ""},
    )


def _corpus() -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    import fi_corpus_reconcile as fr

    plan = fr.review_plan(fr.Paths())
    tranche = {s: plan[s] for s in CORPUS_TRANCHE_A}
    return {
        "sources": list(CORPUS_TRANCHE_A),
        "documents_to_review": sum(v["to_review"] for v in tranche.values()),
        "documents_admitted_after_review": sum(v["admitted_after_review"] for v in tranche.values()),
        "flagged_deferred": sum(v["deferrable_flagged"] for v in tranche.values()),
        "tokens_frozen_v1_tokenizer": fr.tranche_tokens(fr.Paths(), CORPUS_TRANCHE_A, defer_flagged=True),
        "held_back": {s: plan[s] for s in plan if s not in CORPUS_TRANCHE_A},
        "command_after_review": (
            'python scripts/fi_corpus_reconcile.py record-approval --signer "<owner>" --statement "<own words>" '
            f'--not-synthetic-basis "<own words>" --sources {",".join(CORPUS_TRANCHE_A)} --defer-flagged '
            '[--reject DOC_ID="[rights|authorship|quality|other] reason" ...] && python scripts/fi_corpus_reconcile.py freeze'
        ),
    }


def draft() -> dict:
    _regen_a0()
    a0 = json.loads(A0_DRAFT.read_text())
    tree = checks.source_digest(ROOT)["sha256"]
    if a0["source_tree_sha256"] != tree:
        raise SystemExit("A0 draft does not bind the current tree")
    for path, check in (
        (A0_DRAFT, lambda p: a0_deep_plan.require_plan_approval(p, tree)),
        (F4_DRAFT, lambda p: pub.require_approval(p, ROOT)),
    ):
        try:
            check(path)
            raise SystemExit(f"ERROR: unsigned {path.name} was accepted")
        except PermissionError:
            pass
    bundle = {
        "kind": "nightfall-zero consolidated owner approval bundle", "status": "UNSIGNED DRAFT", "approver": "", "signed_on": "",
        "components": {
            "a0_deep": {"draft": str(A0_DRAFT.relative_to(ROOT)), "draft_sha256": _sha(A0_DRAFT), "source_tree_sha256": tree,
                        "limit_usd": a0["a0_limit_usd"], "expected_usd": a0["expected_usd"], "worst_case_usd": a0["worst_case_usd"]},
            "f4_02_publish": {"draft": str(F4_DRAFT.relative_to(ROOT)), "draft_sha256": _sha(F4_DRAFT),
                              "expected_usd": json.loads(F4_DRAFT.read_text())["expected_usd"], "worst_case_usd": json.loads(F4_DRAFT.read_text())["worst_case_usd"]},
            "corpus_v2_tranche_a": _corpus(),
        },
        "worst_case_total_usd": round(a0["worst_case_usd"] + json.loads(F4_DRAFT.read_text())["worst_case_usd"], 4),
        "not_included": "First Intelligence campaign (research/first-intelligence/authorization.draft.json, USD 12.00 proposed): separate signature after the A0 results",
    }  # fmt: skip
    BUNDLE.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n")
    return bundle


def sign(approver: str) -> dict:
    if not approver.strip() or approver.strip().upper().startswith(("PENDING", "<", "TODO")):
        raise SystemExit("--approver must be the owner's name")
    bundle = draft()
    today = str(datetime.date.today())
    for src, dst in ((A0_DRAFT, A0_SIGNED), (F4_DRAFT, F4_SIGNED)):
        d = json.loads(src.read_text())
        d.update(approver=approver.strip(), signed_on=today)
        dst.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    a0_deep_plan.require_plan_approval(A0_SIGNED, bundle["components"]["a0_deep"]["source_tree_sha256"])
    pub.require_approval(F4_SIGNED, ROOT)
    A0_LAUNCH.write_text(json.dumps({"a0": str(A0_SIGNED.relative_to(ROOT))}) + "\n")
    F4_LAUNCH.write_text(json.dumps({"publish": str(F4_SIGNED.relative_to(ROOT))}) + "\n")
    signed = {**bundle, "status": "SIGNED", "approver": approver.strip(), "signed_on": today}
    (HERE / "approval-bundle.signed.json").write_text(json.dumps(signed, indent=1, sort_keys=True) + "\n")
    files = [A0_SIGNED, A0_LAUNCH, F4_SIGNED, F4_LAUNCH, HERE / "approval-bundle.signed.json"]
    return {
        "signed": [str(f.relative_to(ROOT)) for f in files],
        "next": "git add <these files> && git commit -m 'auth: owner signs A0-deep + F4-02 publication' && git push origin HEAD",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "sign"])
    ap.add_argument("--approver", default="")
    a = ap.parse_args()
    print(json.dumps(draft() if a.cmd == "draft" else sign(a.approver), indent=1))


if __name__ == "__main__":
    main()
