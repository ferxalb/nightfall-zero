# OPT-05 acceptance recovery — stopped at CPU launch

OPT-05 remains OPEN. OPT-06 was not started. No push, local tests, real-data training, corpus admission, architecture/default/tolerance changes, or new dependencies.

Infrastructure changes: mount all scripts (including f2_review_packet.html), mount the archived gpu_fp32_sweep.json required by test_policy, digest both plus the already-mounted bf16_thresholds.json, verify the source before execution, and remotely probe required imports and collect the entire pytest suite before running it. Regression checks were added without executing tests locally. Lint and git diff --check passed. Idle retention is two seconds. Audit found other repository resource reads already covered by mounts: uv.lock, source registry, canonical config, accounting.py and init_report.py. F2 tests use temporary review fixtures, not pilot corpus data.

Fresh authorization files were generated outside Git. All four plan digests matched the preceding record; exact plans and digests are in runs.json. Prices verified at https://modal.com/pricing on 2026-12-03 UTC: A100-80GB $0.000747/s; CPU $0.0000131/core/s; memory $0.00000222/GiB/s. Prior failed CPU app ap-gkYubf7lEqo9ay5zf2WOWp billed $0.00061678, leaving $1.49938322. Planned timeout costs total $1.4467368 excluding startup/idle overhead. Other older GPU apps in billing are outside this acceptance sequence.

Attempted source SHA-256: `b6fb369b753463ead6747d16f659ad9463bd8441f92459b999a544bb7bc66d62` (85 files).

CPU launch failed with `ModuleNotMountable: rina has no spec - might not be installed?`. The existing redundant add_local_python_source("rina", "infra") requires rina to be importable in the local launcher, despite its explicit /repo/src mount. Modal app ap-Z8nsdkO3RrKShl7OO0734r stopped immediately, with zero functions created. No remote preflight or tests executed. Canonical Linux count for this attempt: **0 executed; collection not reached**. No Foundation F1 result can be inferred.

Stopped at the first failed gate; no retry. GPU parity, matrix, synchronization attribution and optimizer-step throughput were not run and have no new results. No new fastest validated configuration can be recommended; retain the canonical configuration pending acceptance evidence. Prior optimization measurements remain archived evidence only.

After stopping, removed the redundant rina Python-source mount entry; rina remains supplied by /repo/src and PYTHONPATH. Final unexecuted source SHA-256: `3ab1b6a160faaf8c40c9ef4ca362fbe5bad006c2c3eed975008a7b9ce3cd553f` (85 files). See final-source-manifest.json for exact file hashes. This tree has not been remotely validated. The generated approvals bind the attempted tree and must not be reused.

Billing-after.json currently contains no recovery-app row; this is pending billing, not proof of final zero cost. The combined reported acceptance charge is $0.00061678 so far. Raw launch output, stopped-app lifecycle and billing snapshots are preserved alongside this report. Original opt05/runs.json and cpu_test_suite.log are byte-identical to their pre-recovery hashes recorded in runs.json.

Remaining F2 blockers: review sample has 0 approved and 50 undecided (existing review-status.json); no approved frozen snapshot; no frozen train-only tokenizer; no document packer; no complete trainer/schedule/evaluation/Gate D baselines; no A100 evidence for new OPT-05 backends or full optimizer steps. Review, signing and corpus admission were not performed.
