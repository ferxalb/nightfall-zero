# Genesis 27M: one approval (request `d24910541b2fc546beb507c0d5fb68a8c458cc1386ecae942b4ae144d3143db4`)

Nothing is admitted yet. Each record passed or failed automated gates; failures are quarantined individually
(`quarantine-exceptions.jsonl`, 235 ids + reason codes, no text). You approve **sources**, once.

| Source | Admitted by gates | Tokens | Quarantined exceptions | Snapshot (predicted) |
|---|---|---|---|---|
| common-pile (LibreTexts, PressBooks, PD Review) | 2,164 docs | 4.14M (2.42M if share-alike excluded) | 219: 211 near-duplicates, 7 bare "PD" licence, 1 too short | A `4a36f0f7…` (cumulative: frozen 217e858e + fresh) |
| standard-ebooks | **0 new**: 13 works already in the frozen corpus | 0 | 3 "courtesy of" works; 13 duplicates | none |
| oasst1 (Apache-2.0) | 11,261 conversations | 5.40M | per-reason message counts in the request (mostly non-English and non-leaf branches) | B `0cf58f93…` |
| dolly15k (CC-BY-SA-3.0) | 10,526 no-context pairs | 1.63M | 4,467 copied-context rows, 9 contact-pattern rows | C `d73e2174…` |

Gates per record: licence allow-list, author + URL present, text sha256 matches, ≥400 chars, no email/phone pattern,
13-gram containment <20% against the whole frozen corpus and earlier new docs, no exact duplicates; OASST: synthetic=false,
not deleted, review passed, pii label present and zero, English; Dolly: no copied context. Family-level splits.

## Unresolved risks (yours to accept)
1. **Share-alike.** 798 Common Pile docs and all of Dolly are CC-BY-SA. Whether a model trained on them must be SA is unsettled.
   Recommended: accept, weights stay private, attribution list ships with each release; public weights need legal review.
   Excluding SA drops Stage A fresh to 2.42M tokens and removes Stage C entirely.
2. **Privacy.** Regex + OASST pii labels only; no human read of conversation text.
3. **Authorship** of OASST/Dolly/Common Pile rests on dataset cards, not per-record checks.
4. **Volume.** Fresh data adds ~4.1M tokens to ~9.9M seen so far. Data, not GPU budget, limits language quality.

## To approve (owner only; recommended)
```
python scripts/genesis27m_admission.py approve --signer "<your name>" --statement "<your words>" \
  --sources common-pile,oasst1,dolly15k --share-alike accept \
  --not-synthetic-basis "<basis>" --request-sha256 d24910541b2fc546beb507c0d5fb68a8c458cc1386ecae942b4ae144d3143db4
```
Then `python scripts/genesis27m_admission.py freeze` (agent) verifies the frozen ids equal the table above, writes one
ReviewDecision per record citing your signed file, and training continues from `checkpoint.pt`.
