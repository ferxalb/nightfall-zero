# ADR-0006: Source-family review with human-signed admission rules

Status: **protocol adopted by owner directive (F2, 2026-12-01)**, which resolves RFC-002 blocker B-REVIEW with option (b). The parameters below are this ADR's proposals. Each family's rule takes effect only when a human signs it. **No rule has been signed and no document is approved.**

## Policy change (minimal)

`research/data-policy.md`: "document-level reuse review, human approval" may now be satisfied for a document by a **human-signed admission rule for its source family**. This holds only if the document also passed every automated per-document provenance check and the family's stratified review sample passed. Everything else is unchanged. A dataset-level license still does not establish document-level rights: the rule is backed by evidence from the sample plus per-document checks, not by the license alone. `admission_violations` is unchanged. A rule-admitted record must still carry a `reviewer`, `review_evidence`, `rights_evidence`, `authorship_evidence` and the rest.

## Protocol

1. **Family** = one registered source, one collection, a written *frame definition* and one extraction path (e.g. "GovInfo BILLS, 118th Congress, introduced versions, HTML rendering"). A rule never covers documents outside its frame.
2. **Frame** is fetched through the normal acquirer and archived write-once with SHA-256. The sample is a deterministic function of (frame bytes, seed).
3. **Stratified sample**: in each stratum, rank by SHA-256(`seed:id`) and take the lowest. Allocation is proportional with a per-stratum floor. This removes PRNG and version dependence.
4. **Pilot** runs the existing engine (`rina.data.pilot.run_pilot`): acquire → archive/quarantine → extract → quality → **per-document provenance checks** → dedup → review queue. Any check problem sets `approval_status=quarantined` (fail-closed). A rule can never admit a quarantined document; only an individual human `ReviewDecision` can.
5. **Human review sample**: a stratified subsample of queued documents (default N=50 per family, a judgement rather than a derived number), reviewed one by one against the RFC-001 §4 checklist. Each one gets a `ReviewDecision`.
6. **Gate** (`family_rule.sample_gate`): every rejection reason starts with a class tag `[rights]`, `[authorship]`, `[quality]` or `[other]`. An untagged rejection counts as `[rights]`. Every sampled document must be decided, and conflicting decisions block the gate. If any sampled document has a *rights or authorship* failure, the whole family goes back to quarantine and no rule may be signed. Quality-only rejections do not trip the gate. They are counted and reported.
7. **Admission rule** (to be signed by a human; applied by `rina.data.provenance.family_rule.apply_rule`, which refuses unless the gate passed and the rule's `decision_log_sha256` matches the log byte for byte). It records: family id, frame file hashes, seed, the predicates (`problems == []`, no objective quality failure, not an exact or near duplicate of an admitted document), the assigned `license_id` and author attribution, the signer, the date, and the SHA-256 of the sample-decision log. Rule-generated records set `reviewer` = signer and `review_evidence` = [rule id, decision-log hash].
8. **Re-evaluation**: changing the extractor version, checks, frame or source terms voids the rule for documents affected by the change.

## Consequences / failure modes

- A family rule accepts a residual error rate that the sample cannot bound to zero. With 50 clean samples, the one-sided 95% upper bound on the family's failure rate is about 6% (rule of three: 3/50). Per-document checks exist to catch the known failure classes. Residual risk is accepted by the signer, not hidden.
- Checks are regex heuristics. They fail closed on false positives, such as a bill amending title 17 that mentions "copyright". They cannot detect unmarked third-party text.
- The protocol records evidence. It does not verify that the reviewer actually read it (same caveat as ADR-0001).

## Owner decisions (resolved 2026-12-01, F2 directive)

- **D1 domain**: `legal` added to `DEFAULT_DOMAINS`.
- **D2 rights-status id**: `US-GOV-17-USC-105`, an internal identifier (not SPDX), stored in `license_id` (`govinfo.US_GOV_RIGHTS_ID`).
- **D3 private bills**: stay quarantined (`possible_private_bill_names_individuals`).
- **D4**: `govinfo-bills` confirmed by the owner as the pilot source.

Still open, and the signer's to fill in on the rule: `author` attribution, `not_synthetic_basis`, `signer`, `signed_on`.
