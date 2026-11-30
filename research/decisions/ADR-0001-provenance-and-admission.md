# ADR-0001: Provenance schema v2 and fail-closed admission
Status: accepted (pending owner review). **Decided without owner guidance:** allowed-license set is caller-supplied (none hardcoded); `family_id` and `split` are required for admission.
- **Motivation:** corpus validity depends on rights, human authorship and no synthetic text; absence of evidence must block admission.
- **Design:** pydantic `DocumentRecord` (forbid extras, frozen). `admission_violations` returns *all* reasons; requires approved + quality passed + `not_synthetic` + allowlisted license + rights/authorship/review evidence + reviewer + author + revision + extraction trace + language + domain + family + split. Unknown = explicit `"unknown"`/empty list.
- **Alternatives:** single `approved: bool` (v1) — rejected: no evidence trail. Detector-based authorship check — rejected: no universal detector exists.
- **Failure modes:** a reviewer can still enter false evidence; the schema records, not verifies, it. Evidence strings are free text.
- **Reversibility:** v1→v2 via `migrate_record` (always demotes to pending_review). **Acceptance:** `tests/unit/test_provenance.py`.
