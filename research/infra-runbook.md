# Infrastructure runbook (Modal)
1. Dry run (free, local): `modal run infra/modal/app.py::plan_cpu` / `::plan_gpu` (prints plan, cost, hash). Needs `pip install -e '.[cloud]'` and a configured Modal token (token lives in Modal config, never in Git).
2. Owner reviews plan, writes `{"plan_sha256": "<hash>", "approver": "<name>"}` to a file outside Git.
3. Launch: `modal run infra/modal/app.py::storage_inventory --authorization <file> --limit-gib <N>`; GPU: `::gpu_check --authorization <file>`.
4. Volumes: after writes call `volume.commit()`; readers call `volume.reload()` (see https://modal.com/docs/guide/volumes). Single writer per checkpoint/manifest.
Status: **never launched**. Storage capacity unconfirmed — set `--limit-gib` before any data transfer.
