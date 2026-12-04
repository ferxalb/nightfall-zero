# First Intelligence: RiNA you can run today

## Run RiNA (CPU is enough: 5.6M parameters, about 300 tokens/s)

```bash
uv sync --frozen --extra neural --extra tokenizer && uv pip install huggingface_hub
# frozen v1 snapshot + tokenizer (HF dataset frozen/ parts; tar sha256 d6d8e4e1…)
for i in 0 1 2 3 4 5; do curl -sfL -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/datasets/ferxalb/nightfall-zero-corpus/resolve/c97e4f47de8cf87f57230045d98dcb9d2551fb2d/frozen/f3-frozen-b64.part0$i.txt"; done \
  | base64 -d > /tmp/f3-frozen.tar.xz && sha256sum /tmp/f3-frozen.tar.xz && mkdir -p data/f3 && tar -C data/f3 -xJf /tmp/f3-frozen.tar.xz
python scripts/rina_checkpoints.py pull              # 24 checkpoints, verified against integrity.json + hub LFS sha256
python -m rina.inference.cli repl                    # interactive; the default checkpoint is the selected one
python -m rina.inference.cli serve                   # web UI at http://127.0.0.1:8765 (localhost only)
python -m rina.inference.cli generate "def parse(" --temperature 0.7 --seed 3
python -m rina.inference.cli score "The court held that the statute applies."
```

RiNA is a **base model**: it continues text and does not follow instructions. Generation carries the recurrent state, so memory
stays at 128 KiB per sequence whatever the length. Incremental decoding matches a full forward to within 1.05e-5 in the logits.

## Which checkpoint, and why (`SELECTION.md`, `selection.json`)

The rule was declared before measuring. All 24 hub checkpoints were scored on the v1 validation split (655,450 targets, 2.57 MB);
the test split was never read.
- **Reproducibility:** the CPU re-evaluation reproduces the A100-recorded bits/byte of all 3 F3-A seeds within 1.04e-7.
- **Selected:** `f4-01-20261204/s20261212/a4_global_replay_lr1e-4` (sha256 `c839636f…`), **1.8862 bpb**. The best F3-A seed is
  1.9092. The margin, 0.0229, clears the seed spread of 0.0216.
- **Per domain (selected):**
  - legal: 1.272
  - programming: 1.861
  - natural sciences: 2.009
  - narrative: 2.035
- **Reading:** the a4 arms are the base model plus 300 replay updates on train data. The gain says F1 was under-trained, not
  that adaptation helps.

## What RiNA can do now (`SAMPLES.md`; rule declared beforehand in `SAMPLES-RULE.md`)

Inputs: 12 validation prompts and 8 hand-written open prompts. Each was decoded greedy and with 3 sampled seeds, for 96 new
tokens. Every run was repeated once, and all 80 runs per checkpoint matched their repeat exactly.
- **Greedy decoding loops.**
  - Mean distinct-bigram fraction 0.217 (selected) and 0.197 (best F3-A).
  - Identical-token runs longer than 8 tokens: 4/20 items (selected) and 9/20 (best F3-A); the longest is 94.
- **Sampling (T 0.8, top-p 0.95) avoids loops but not incoherence.** Distinct-bigram is 0.97, and the output has local syntax
  and domain vocabulary but no meaning. For example, code prompts give Python/C-API-shaped fragments.
- **Agreement with the true continuation is near zero:** 0.014 of greedy tokens (selected) vs 0.012 (F3-A).
- **Verdict:** the selected checkpoint is slightly better on every aggregate, but it is not yet a usable generator.
  `DECISION.md` gives the measured capability and the pre-declared usable-v0 criterion.

## Path to Genesis Alpha

| step | state | owner action |
|---|---|---|
| campaign (`CAMPAIGN.md`): ladder d256–d512, then 3 seeds of the rule-chosen width | code, configs, plan, workflow, unsigned draft ready; CPU smoke run done | sign `authorization.draft.json`, write `LAUNCH` |
| A0-deep profiling (`a0/`): kernel breakdown, Tensor Core share, FP32/TF32/selective-BF16 with parity, fused AdamW, chunked CE, torch.compile, GDN/MoE backends, sizes d384–d768 | job, workflow, tests ready; CPU dry run 34/34 arms ok (not A100 evidence); expected USD 0.76, worst case 0.97, within the existing A0 limit of 1.00 | regenerate the draft (`a0/make_draft.py`), sign it, write `a0/LAUNCH`; then re-cost the campaign from the measured tokens/s and set `precision` if parity holds |
| corpus v2 (`corpus/`) | 2,254 of 2,483 eligible, 229 quarantined (OpenStax 200, ebook editions 29); 0 duplicates against v1; objectives excluded; batch train 8.31M tokens, Genesis Alpha v1+v2 14.97M; predicted snapshot `71a01c6c…` | review the 475 flagged documents, sign once (`fi_corpus_reconcile.py record-approval`), `freeze`, then publish v2. **The HF corpus dataset is currently PUBLIC: make it private first** |
| F4-02 checkpoint publication | draft re-verified 2026-12-04 (plan, manifest, sources, checkpoints, protected history 5/5); the workflow now also listens on `main` and this branch | sign `research/f4/f4-02-publish-authorization.draft.json`, write `research/f4/LAUNCH-F4-02-PUBLISH` |

F5 (SEI-r32, Monarch, HiRes, block projections) stays parallel research. No new architecture chain starts before the campaign
produces checkpoints.
