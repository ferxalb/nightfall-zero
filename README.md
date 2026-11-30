# NIGHTFALL ZERO — RINA Genesis

Research scaffold, v0.1.0. No pretrained weights, no bundled corpus.

## Start

Use Python 3.11 and install a CUDA-compatible PyTorch wheel following <https://pytorch.org/get-started/locally/> .

```sh
python -m pip install -e '.[dev]'
python scripts/inspect_hardware.py
pytest -q
python scripts/validate_corpus.py data/manifests/approved.jsonl
```

The final command intentionally fails until a nonempty approved manifest exists. No training command is provided yet. The cell is a minimal causal recurrent experiment, not the complete RINA architecture. Random/constant tensors in unit tests are not training data.

## Next gate

Approve real source documents, freeze splits, implement tokenizer and baseline, then profile a causal model on the actual A100. Do not start training before these gates.
