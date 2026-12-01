# Foundation F1 — research handoff

The ten files from the original research bundle are preserved byte-for-byte in this directory. REPORT.md and CONTRACT.md describe the historical research state, not the current branch status. Start with those two documents.

The sequential F0 runtime remains unchanged. F1-A and F1-B are standalone research prototypes; the production backend flag, padding contract, CUDA/BF16 parity, independent plasticity and structural growth remain implementation tasks.

From this directory, verify the evidence with `sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). Reproduce in a temporary directory because three probes overwrite their adjacent JSON results:

```sh
tmp=$(mktemp -d)
cp *.py "$tmp/"
(cd "$tmp" && python f1_reference.py && python probe.py && python integration_probe.py && python faithful_probe.py)
```

Use Python >=3.11 and PyTorch >=2.5,<3; original CPU experiments used Python 3.13.5 and PyTorch 2.10.0+cpu. Numerical differences across environments are possible. Check assertions and reported tolerances rather than expecting identical JSON hashes on rerun. No training data is included or generated for training. No GPU launch is authorized.

Next local task: integrate the block operator behind an explicit flag while preserving F0 defaults; add independent regression tests before changing initializations or comparing F1-B. See CONTRACT.md for ordered gates.
