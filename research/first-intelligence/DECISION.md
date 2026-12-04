# Before signing the First Intelligence campaign: five answers (2026-12-04)

Every number below was measured or read from a file named next to it. Nothing marked ASSUMPTION is evidence.

## 1. Real capability of the current checkpoint

Selected: `f4-01-20261204/s20261212/a4_global_replay_lr1e-4` (`selection.json`), 5.58M parameters, frozen v1 validation split.

| measure | value |
|---|---|
| validation bits/byte | **1.8862** (best F3-A seed 1.9092; seed spread 0.0216) |
| Witten-Bell trigram on the same split | 1.9260: RiNA is only **~2% better** than a count-based trigram |
| CE gain vs trigram, per domain | programming 5.3%, natural sciences 2.4%, legal 0.8%, narrative 0.8% |
| context use (CE at context n minus CE at 512) | +0.467 at 8 tokens, +0.095 at 32, +0.007 at 128: it uses about 32–128 tokens |
| generations (`SAMPLES.md`, 20 prompts, 96 tokens) | greedy mean distinct-bigram **0.217** (loops such as "and, and, and"); 4/20 identical-token runs > 8, the longest 94; sampled distinct-bigram 0.97 with local syntax and domain vocabulary but no coherence; token agreement with the true continuation 0.014 |

Reading: a working base model that learned local statistics and some programming structure. It is **not usable** as a
text generator yet. F1 stopped on its step budget while the curve was still falling.

## 2. Effective GPU performance

| measure | value | source |
|---|---|---|
| F1 FP32 core training step, A100-80GB | 331k supervised tok/s (median); best 355,811 | `research/f3a/results/f1-s*/summary.json` |
| achieved compute | ≈ 7.1 TFLOP/s = 36% of FP32 peak, 4.5% of TF32 peak, 2.3% of BF16 peak | 21.4M train FLOP/token × tok/s |
| end to end (with eval and I/O) | ≈ 235k tok/s | same |
| cost | USD 2.59 per 1B training tokens | `campaign.json` |

The GPU is mostly idle: d=256 GEMMs are too small, and FP32 does not use Tensor Cores. **A0-deep** (USD 1.00 limit, expected
0.76, worst case 0.97) measures the kernel breakdown, the Tensor Core share, TF32/selective-BF16 parity, fused AdamW, chunked CE
and widths d384–d768. It is **not run**: it needs the owner's signature (`sign_bundle.py sign`), and this container has no Modal
credentials. The CPU dry run (`a0/cpu-dryrun.json`) only proves the job executes; it is not A100 evidence.

## 3. Unique tokens available (v1 BPE-8192 tokenizer)

| corpus | unique train tokens |
|---|---:|
| v1 (frozen, the only admissible one today) | 6,660,568 (6,659,600 supervised positions) |
| v1 + corpus v2 tranche A (10 sources, after the owner's review) | 13,414,566 |
| v1 + every eligible v2 document | 14,968,816 |

At 6.66M tokens, 16 passes = 107M tokens = USD 0.28 of F1 compute. **Data, not compute, is the binding constraint.**

## 4. Optimal parameter scale for the budget

- **Compute-optimal (Chinchilla, ~20 tokens/param) is not the right frame:** compute is a few dollars.
- **Data-constrained (Muennighoff et al. 2023):** repeated tokens lose value after about 4 passes, and returns vanish around
  16. Feasible exposure is roughly 4–16 passes of 6.7M (v1) or 13.4M (v1 + tranche A) tokens.
- **Parameters:** this exposure supports roughly 5–20M parameters. ASSUMPTION: this extrapolates the paper's fits from far
  larger scales.
- **Candidates:**
  - F1-d256 (5.6M) and W-d384 (10.9M) are the likely optimum.
  - W-d512 (18.0M) is the upper probe.
  - W-d768 (37.2M) would see under 0.5 unique tokens per parameter, so it was removed.
- **How the campaign settles it:** phase L measures the ladder instead of assuming it. The pre-declared rule takes the
  smallest width within the seed spread of the best.
- **Budget:** ladder expected USD 2.63; worst case for the whole campaign USD 11.48. The proposed limit drops from 18.50 to
  **12.00** (`budget.json`, `authorization.draft.json`).

## 5. Success criterion for the first usable model (pre-declared)

**Go (worth continuing):** validation bpb < 1.8862 − 0.0216 = **1.8646**. This is the rule bound in the campaign
authorization.

**Usable-v0:** every condition must hold, measured on v1 validation and with the `rina_demo.py` prompts:
1. bpb ≤ **1.733**, at least 10% below the trigram;
2. in every domain, CE at least 7% below the trigram;
3. the 3 main seeds agree within the F3-A seed spread (0.0216);
4. greedy outputs over 96 tokens:
   - maximum identical-token run ≤ 8;
   - mean distinct-bigram fraction ≥ 0.6 (today 0.217);
5. context use: CE(32) − CE(512) ≥ 0.1.

The F3-A fits extrapolate to about 1.80 bpb at 8 passes on v1 (an upper bound on the benefit). Reaching 1.733 therefore
probably needs v2 data, a wider model, or both. A failure is reported as a failure.

## Recommendation (order)

1. **Owner: one signature for A0-deep + F4-02 publication** (worst case USD 1.03 total):
   `PYTHONPATH=src:. python research/first-intelligence/sign_bundle.py sign --approver "<owner>"`, then commit and push the
   files it lists.
2. **Owner: review corpus v2 tranche A** (`corpus/`): 376 documents to review, 45 flagged documents deferred, GovInfo held back.
   Then run `record-approval` and `freeze`. **Make the HF corpus dataset private first: it is currently PUBLIC.**
3. **After A0:** re-cost the campaign from measured tokens/s and set `precision` if parity holds. Bind v2 (`fi_plan.SNAPSHOT`,
   `UNIQUE_TRAIN_TOKENS`) and re-run `make_authorization.py`.
4. **Then sign the campaign** (limit USD 12.00, or lower after A0). Running it now on v1 alone is possible but would spend the
   signature on half the data.
