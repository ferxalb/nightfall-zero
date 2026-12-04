# RiNA Genesis IGNITION-01

The 5,575,944-parameter Foundation completed 1,632 FP32 AdamW updates on a US A100-80GB. Validation improved from 1.88388 to 1.83075 bits per byte, a 2.82% reduction from the strongest reproducible F4-02 parent and a 4.95% reduction from the Witten–Bell trigram. The checkpoint remains below usable-v0 capability. [Validation curves](validation-curves.png)

## Training and validation

The v1 snapshot contains 6,660,568 training tokens and 6,659,600 unique supervised positions. IGNITION used eight passes, or 53,276,800 additional supervised exposures and zero new training positions. The checkpoint lineage has 106,922,271 total supervised exposures. Validation improved at every recorded point and the run stopped at the epoch limit.

The parent reproduced its recorded validation cross-entropy of 5.112814881114053 before training. The run verified checkpoint and topology digests, optimizer parameter order and options, moment shapes and finiteness, and per-parameter step counts. It carried over the parent weights, AdamW moments and RNG state. It started a new warmup and cosine schedule for the full-corpus stream because F4-02 did not serialize its scheduler.

| Frozen v1 validation | Parent | IGNITION-01 |
|---|---:|---:|
| Cross-entropy, nats per supervised token | 5.11281 | 4.96862 |
| Bits per byte | 1.88388 | 1.83075 |
| Legal bits per byte | 1.27077 | 1.20666 |
| Narrative essays bits per byte | 2.03393 | 1.97620 |
| Natural sciences bits per byte | 2.00556 | 1.95169 |
| Programming bits per byte | 1.85834 | 1.82530 |
| Matched CE advantage of 512 over 32 tokens | 0.10737 | 0.10980 |
| Mean distinct-bigram fraction across 12 greedy continuations | 0.286 | 0.344 |
| Maximum identical-token run across 12 greedy continuations | 62 | 62 |

Cross-entropy improved relative to the v1 trigram in programming (7.17%), legal (5.89%), natural sciences (5.21%), and narrative essays (3.64%). Only programming cleared the registered 7% per-domain gain.

The context probe scores matched target positions in the same 128 validation rows. The generation diagnostic uses 64 generated tokens per fixed prompt. The complete 12-pair archive retains both outputs and the document reference for every prompt. It includes successes and failures. The 62-token repetition exceeds the usable-v0 limit of eight. The 1.83075 bpb result exceeds the 1.733 limit. The 64-token generation diagnostic is shorter than the registered 96-token diversity check.

## Knowledge and executable code

The registered public development probes used the same tokenizer and settings on both SHA-256-verified checkpoints. Knowledge scored 20/55 (36.4%) before training and 18/55 (32.7%) afterward. The after-checkpoint Wilson 95% interval was 21.8%–45.9%. This sample provides no evidence of a knowledge gain. The usable-v0 target is 60%. Both checkpoints scored 0/30 on greedy executable Python pass@1 and 0/30 with ten sampled completions per task in the isolated runner. The greedy target is 10%. [Development evaluation](https://github.com/ferxalb/nightfall-zero/actions/runs/47421177750)

## Efficiency and cost

The optimizer loop averaged 340,092 supervised targets/s. The trainer averaged 235,048 supervised targets/s across its 226.66-second measured training and validation window. Peak CUDA allocation was 6.88 GiB. Modal's app-scoped billing reported USD 0.48753653, or 109.28 million additional supervised exposures per billed dollar. The trainer's rate-based estimate covered the measured loop window and was USD 0.19472. The dedicated app billing record supplies the cost used in the efficiency calculation. Fresh Tensor Core, DRAM bandwidth and per-kernel measurements remain pending the separately scoped profiling campaign.

## Checkpoint and private generations

The selected checkpoint is `nz-fi/ignition-01-20261204/step-001632.pt` with SHA-256 `b7acae501ffd0ed863487ee1ca38ee9bbe148252c2a3201ec6f7e13f2efeab99`. The volume also holds full training state and the earlier evaluation checkpoints. Its private generation archives are `diagnostics-before.private.json` and `diagnostics-after.private.json` under the same prefix. The app link requires the project's Modal workspace access. [Modal execution and private artifacts](https://modal.com/apps/enosislabsoff/main/ap-NB1DA0CjYOaDmWDe4AwFJm)

Use this checkpoint as the starting model in the next session. The private Hugging Face revision is `8062760eac1e2afb99fe66bc3dec7bd64a480053`. The repository contains `checkpoint.pt` and its matching `manifest.json` under `ignition-01-20261204/`. The upload verified the checkpoint SHA-256 against Hugging Face LFS and checked the repository visibility. [Private Hugging Face checkpoint](https://huggingface.co/ferxalb/nightfall-zero-checkpoints/tree/8062760eac1e2afb99fe66bc3dec7bd64a480053/ignition-01-20261204)

The interactive REPL accepts the selected checkpoint and F4-02 parent as separate SHA-256-verified inputs. The `/compare` command runs a prompt against both checkpoints under identical decoding settings. Save the matching `manifest.json` beside each checkpoint and use the frozen `tokenizer-bpe8192-f3` directory. The explicit baseline overrides the historical F4-01 default. [Inference code](https://github.com/ferxalb/nightfall-zero/blob/ignition-01/src/rina/inference/cli.py)

## Next scale

Retain 5.58M parameters for the next controlled experiment. The first 26.13M additional exposures gained 0.03921 bpb and the remaining 27.15M gained 0.01392. The fixed training probe improved faster than validation, widening the endpoint gap by 0.06644 nats. These observations show diminishing returns under the measured replay and learning-rate schedule. The schedule decay prevents attributing the slowdown to data saturation alone.

After consolidated A1 admission, compare fresh A1 exposure against v1 replay on the same checkpoint with matched exposure and learning-rate schedule. Use fixed v1 validation, programming and narrative domain loss, context, and development capabilities to determine whether added data changes the acquisition rate. Preserve 10.9M for a later matched capacity probe and 18M for a subsequent scale decision. A1 has 375 proposed admissions and awaits owner approval and private snapshot access. The Rust Book pilot independently resolved 676 code and output directives. Its 98 provisionally eligible chapters remain in quarantine. [A1 tooling](../../scripts/fi_corpus_a1.py) · [Rust Book tooling](../../scripts/fi_rust_book_quarantine.py)

Independent final scoring awaits a sealed knowledge, code and unseen-document holdout. Keep the locked final checkpoint hashes and this scale decision fixed through final scoring. [Final evaluation procedure](https://github.com/ferxalb/nightfall-zero/blob/ignition-01/research/ignition-01/FINAL-EVALUATION.md) · [Training run](https://github.com/ferxalb/nightfall-zero/actions/runs/47419033356)
