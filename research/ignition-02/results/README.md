# IGNITION-02 results

Both FP32 arms completed 125 updates and 4,088,000 supervised positions. The candidate used 2,044,000 new A1 positions. Both arms restored the selected IGNITION-01 checkpoint and AdamW state and used the same schedule and domain per slot. [Run](https://github.com/ferxalb/nightfall-zero/actions/runs/47462017210) · [Exposure and source mix](../measured.json)

| Metric | IGNITION-01 parent | Replay control | A1 candidate |
|---|---:|---:|---:|
| A1 validation, bits per byte ↓ | 2.32234 | 2.32033 | 2.19846 |
| v1 validation, bits per byte ↓ | 1.83075 | 1.83089 | 1.83120 |
| v1 natural sciences, bits per byte ↓ | 1.95169 | 1.96993 | 1.97416 |
| Public development knowledge | 18/55 | 18/55 | 18/55 |
| Executable Python, greedy | 0/30 | 0/30 | 0/30 |
| Executable Python, any of 10 samples | 0/30 | 0/30 | 0/30 |
| Mean distinct-bigram fraction, 96 tokens ↑ | 0.251 | 0.398 | 0.331 |
| Longest identical-token run, 96 tokens ↓ | 94 | 92 | 56 |

The candidate improved A1 validation by 5.25% relative to replay. The improvement was concentrated in programming. On public development knowledge it gained one item and lost one relative to each baseline. The v1 natural-science loss rose 0.02247 bits per byte from the parent, above the 0.02 retention threshold. The generation metrics cover twelve fixed prompts per checkpoint and do not score human-perceived coherence. The A1 loss test measures transfer to held-out text. The public suite does not establish acquisition of specific A1 facts.

The candidate missed the functional and retention gates for continuation. This run does not justify selecting 10.9M or 18M. It shows that the 5.58M model benefited from the fresh data on its validation objective, while leaving the cause of the capability shortfall unresolved.

The two final checkpoints are at `ignition-02-20261204/{control,candidate}/step-000125.pt` on the private Modal volume `nz-fi`. Step 0 and step 63 checkpoints are retained alongside them. The raw 96-token generations are at `ignition-02-20261204/diagnostics-{parent,control,candidate}.private.json` in the same volume. [Endpoint hashes](endpoint-lock.json) · [Modal app](https://modal.com/apps/enosislabsoff/main/ap-QW0KsGASZ3ewEKxf3J5c19)

The app-scoped Modal receipts total USD 0.39496491 for A1 staging and the comparison. GitHub-hosted evaluation and storage charges are outside those two receipts. [Staging bill](../stage-billing.json) · [Comparison bill](billing.json)
