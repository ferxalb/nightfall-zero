# Admission v2 (owner-requested redesign, 2026-12-06)

- Per-record checks are automated (`scripts/genesis27m_admission.py prepare`); a failing record is quarantined alone, never blocks its source.
- The human act is one signed source-level approval bound to the request digest. It is the `ReviewDecision`: `freeze` writes one per record citing it. Without `approval-signed.json`, `freeze` refuses.
- Unchanged: fail-closed `admission_violations`, immutable content-addressed snapshots, training reads only `load_snapshot`, no synthetic data, no text in Git.
- Supersedes the per-document review HTML and the four per-packet gates for these sources only.
- Verified: `freeze` run end-to-end into a temp dir with a throwaway dry-run signature: three snapshots verified clean, ids equal the predictions, sidecars written; no snapshot was written to `data/f3/snapshots`.
