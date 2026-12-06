> **2026-12-06: superseded for the four Genesis sources by `admission-v2/APPROVAL.md` (one signed approval; exceptions quarantined per record).**

# Genesis 27M lineage: what blocks continued pretraining and Stages B/C (2026-12-06)

Lineage head: `genesis27m-stage-a-b64-20261205` (HF `ferxalb/nightfall-zero-checkpoints`, tag of the same name; `checkpoint.pt` sha256
`fb96f317…aa27` holds model + optimizer state for continuation, `step-001208.pt` sha256 `97eccede…834e`). Tokenizer `tokenizer-bpe8192-a1` is unchanged, so the lineage continues; no restart.

## Why nothing further was trained
Every expansion source is `PENDING_OWNER_REVIEW` (`research/genesis-27m/review-packets/index.json`); approved corpus beyond snapshot `217e858e…` is **0**.
Admission requires a human `ReviewDecision` + frozen snapshot (CLAUDE.md); the agent cannot create one and did not.
Training on the already-admitted snapshot again would only add epochs on the same data, not fresh language.

## Pending packets and their gates
| Packet | Use | Size (audited, unreviewed) | Gates (from the packet) |
|---|---|---|---|
| common-pile (LibreTexts, PressBooks, Public Domain Review; CC-BY / CC-BY-SA) | Stage A fresh data | 4,279,885 next-token targets | per-record attribution; cross-source near-dedup + 13-gram contamination vs frozen v1+A1; sign ReviewDecision; freeze incremental snapshot |
| standard-ebooks (16 works) | Stage A narrative | see audit | per-work US-PD year and translator rights; resolve 3 "courtesy of" works; sign; freeze |
| oasst1 (Apache-2.0) | Stage B dialogue | 35,132 texts / 5.15M token positions (pre-filter) | license compliance, no user_id; spot-check English, human-only branches; sign; freeze conversation snapshot + manifest sidecar |
| dolly15k (CC-BY-SA-3.0) | Stage C instructions | 14,996 distinct rows (4,467 copied-context rows excluded) | attribution + share-alike policy for Stage C weights/outputs; sign; freeze |

## Then (agent-executable, within the remaining budget)
1. Freeze incremental snapshot(s) from the signed decisions (`scripts/f3_freeze.py`), publish as a new corpus release on `ferxalb/nightfall-zero-corpus`, record Hub commit + snapshot id + tokenizer hash.
2. Continue pretraining from `checkpoint.pt` on the fresh Stage A data (`continuation` path in `rina.training.fi.run`), then Stage B and C via `infra/modal/genesis27m_train.py` with owner-signed authorizations (`scripts/genesis27m_sign_authorization.py`).
3. Re-run `run_generate` (`--mode generate`) on the same prompts for before/after.
