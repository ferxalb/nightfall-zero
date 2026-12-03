# OPT-05 infrastructure recovery — CPU acceptance passed

The one authorized CPU execution passed. OPT-05 remains OPEN until its three GPU gates pass. No GPU job or dedicated optimizer/training job was launched; no OPT-06, local tests, new local environment, dependency addition, model/default/tolerance change or push.

## Canonical Linux result

- 716 collected in 2.81 s; **716 passed, 0 failed, 0 skipped**, execution 48.39 s.
- Linux x86_64 (gVisor), Python 3.11.18, torch 2.15.0+cu132.
- Required-import preflight exit 0; complete collection exit 0; pytest exit 0; initialization report passed.
- Canonical parameter count: **5,575,944**.
- Approved local and verified remote SHA-256: `9522ad360ebc1ada3f5b8cceb007bb3731850a3621df473104ee4b868fa1328b` (85 files).
- App `ap-sc00v1eQddVB2zDTMtbCd5` is stopped. One invocation, no retries; client elapsed 86.35 s; budget guard did not fire.

Full results and per-module counts: cpu-result.json; raw output: cpu_test_suite.log, collection.stdout/stderr, pytest.stdout/stderr, junit.xml. Two warnings were emitted (NumPy unavailable and a test converting a grad-bearing tensor to a scalar); neither prevented or skipped tests. No dependency was added to suppress them.

## Execution contract and audit

The launcher is `modal run --timestamps -m infra.modal.app::run_job --job cpu_test_suite --authorization <fresh file outside Git>`. Module naming is retained remotely as `infra.modal.app`, avoiding a second `/root/app.py` source identity. Both App automatic source inclusion and add_local_python_source are removed. No local RiNA installation or src path injection is needed for launching.

The Python 3.11 Debian image installs dependencies from existing uv.lock using frozen neural/dev extras and no project installation. Dependency-build pyproject/lock copies under /.uv are removed afterward; authoritative runtime resources live in /repo. The installed dependency environment stays at /.uv/.venv. Modal supplies its SDK and runtime dependencies separately. Image version: 2026-12-03.2.

Every repository file is mounted once using add_local_dir or add_local_file. checks.SOURCE_DIRS/SOURCE_FILES drive both the mounts and source verification, and both use the same bytecode/cache/egg-info exclusion predicate. A static inspection of the unhydrated SDK graph enumerated all 85 mounted files, rejected duplicate destinations, and checked exact manifest equality and file hashes. No network hydration/build/test was performed by that inspection. Full manifest, AST import audit and test resource reads are in static-audit.json.

Runtime cwd is explicitly /repo; PYTHONPATH is /repo/src:/repo; bytecode writes are disabled. The remote preflight confirmed rina resolves under /repo/src, and scripts.f2_review, infra.modal.app/checks/opt05 and tests.conftest resolve under /repo. Its complete sys.path and module origins are retained in cpu-result.json. All test modules were imported by full pytest collection with torch REQUIRED. OpenSSL CLI was checked, and all 71 transport-security tests executed without skips; no external-network access was enabled.

Test resources audited: canonical model YAML, uv.lock, source registry, accounting.py, init_report.py, recorded GPU sweep and the review HTML template. All are included and hashed. Pilot corpus/review data are not mounted: F2 test fixtures use temporary directories. The threshold JSON previously mounted without being digested is now included. Entire tests/src/infra/scripts directories are covered, including non-Python resources. Existing acceptance conditions are retained and any skipped test now rejects CPU acceptance.

Non-executing launcher validation: installed SDK 1.6.3 constructors and module CLI --help succeeded; AST parsing of all Python sources passed; existing ruff executable and git diff --check passed. No local pytest/collection or extra local environment was used. CPU cores and memory requests are also explicit hard limits (2 cores, 8 GiB), with 2-thread CPU library limits, 900 s input timeout, 180 s startup timeout, two-second idle retention, max one container, no retries, network blocked, and no data volumes.

## Plans and budget

Current prices re-read at https://modal.com/pricing on 2026-12-03 UTC: CPU $0.0000131/core/s, memory $0.00000222/GiB/s, A100-80GB $0.000747/s. CPU plan unchanged and verified against the first attempt:

`42c8af15803080439bbe20e61ac45e044e4fb1548208e47249ed4c64d590cdef`

The input-timeout estimate is $0.039564; startup/idle reserve at the same maximum resources is $0.00800072. A fresh owner-approved CPU file was created outside Git and bound to the exact final source digest. The elapsed-time guard covered the entire client launch, including building, and would stop the app after 1080 seconds. Reported actual billing and remaining budget are recorded below and in runs.json; billing snapshots retain resource-level provider charges.

The three existing GPU plans are prepared in gpu-plans.json, each bound to the CPU-validated source digest, explicitly unauthorized and unlaunched. They require fresh owner execution authorization; previous approval files are not reused. Order: parity → execution matrix → full optimizer step. A100-80GB only, FP32, TF32 disabled, no retries.

- gpu_opt05_parity: `11ad622228dbbd410230627dc00b7d0d3c14ccb62bd08ea499f0109766171faf`
- gpu_exec_matrix: `321d76f6cbf4f0d12eac48de571129208e8463e3c286fce7884223666b8cd430`
- gpu_train_step: `9d4d01480693297ec74334c288ceb2ad9e6c3f7179707bf08fdf8d28c64dbbd7`

## Preserved evidence and remaining blockers

Both failed attempts and all their raw evidence remain byte-identical. Their before/after SHA-256 checks are recorded in static-audit.json and runs.json. The previous recovery report was not rewritten.

Remaining OPT-05 gates: GPU parity and synchronization attribution, execution matrix, and complete optimizer-step/equivalence evidence. No fastest new GPU configuration is established by this CPU run. F2 remains blocked by 0 approved documents/50 undecided review samples, no approved frozen snapshot, no frozen train-only tokenizer, no packer, and no complete trainer/schedule/evaluation/Gate D baseline protocol. No corpus review, signing or admission was performed.

Provider-reported actual cost at 2026-12-03T03:58:17.417411+00:00: **$0.00308478**; remaining additional $0.05 budget: **$0.04691522**. CPU and memory only; provider billing may lag. See billing-final.json.
