"""F3-B rule: a signature covers exactly the documents of its signed evidence manifest, never newly acquired ones. Test-only records."""

import json
from pathlib import Path

from rina.data.provenance.hetero_rule import apply_hetero_rule
from tests.unit.test_f3_admission import good, make

ROOT = Path(__file__).resolve().parents[2]


def test_signed_rule_never_extends_to_a_newly_acquired_document():
    recs, extras, texts, dlog, rule, manifest = good()
    new_recs, new_extras, new_texts = make(6)  # six documents; ids 4 and 5 were not in the signed set of four
    new = [r for r in new_recs if r.document_id not in {x.document_id for x in recs}]
    assert len(new) == 2
    approved, excluded = apply_hetero_rule(
        rule, [*recs, *new], {**extras, **new_extras}, {**texts, **new_texts}, dlog, manifest
    )
    assert excluded == {"not_in_signed_manifest": 2}
    assert {a.document_id for a in approved}.isdisjoint(r.document_id for r in new)


def test_committed_signed_rules_are_bound_to_their_f3a_manifests_only():
    signed = ROOT / "research/f3/corpus-20261203/admission/signed"
    total = 0
    for rule_file in sorted(signed.glob("*.rule.json")):
        rule = json.loads(rule_file.read_text())
        manifest = (signed / f"{rule['source_id']}.evidence-manifest.jsonl").read_text().splitlines()
        ids = {json.loads(line)["document_id"] for line in manifest if line.strip()}
        assert ids and all(i.startswith(rule["source_id"] + "--") for i in ids)
        total += len(ids)
    assert (
        total >= 1162
    )  # the F3-A candidates (admitted subset is 1,162); a F3-B document id is not among them by construction
