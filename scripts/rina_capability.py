# ruff: noqa: E501
"""Run the independent capability suite (``rina.inference.capability``) on checkpoints; write a Git-safe JSON.

    python scripts/rina_capability.py                                   # selected + best F3-A (hub copies)
    python scripts/rina_capability.py --checkpoint PATH --sha256 HEX --label NAME   # any other checkpoint

Git-safe: coherence results carry only document ids and scores (no corpus text); knowledge and code items are hand-written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rina.data.learning import fast  # noqa: E402
from rina.inference import capability as cap  # noqa: E402
from rina.inference.runtime import Rina, weights_sha256  # noqa: E402

SNAPSHOT_ID = "1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb"
SNAPSHOT = Path("data/f3/snapshots") / SNAPSHOT_ID
TOKENIZER = Path("data/f3/tokenizer-bpe8192")
HUB = Path("data/f3/checkpoints-hub/49f2485926f5")
OUT = Path("research/first-intelligence/capability/results.json")


def default_models() -> dict[str, tuple[Path, str]]:
    sel = json.loads(Path("research/first-intelligence/selection.json").read_text())
    f3a = min((c for c in sel["candidates"] if c["family"] == "f3a"), key=lambda c: c["validation"]["bits_per_byte"])
    return {
        "selected": (HUB / sel["selection"]["chosen"] / "checkpoint.pt", sel["selection"]["chosen_sha256"]),
        "best_f3a": (HUB / f3a["checkpoint"] / "checkpoint.pt", f3a["sha256"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--sha256")
    ap.add_argument("--label")
    ap.add_argument("--samples", type=int, default=cap.CODE_SAMPLES)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    models = {a.label: (Path(a.checkpoint), a.sha256)} if a.checkpoint else default_models()
    out_path = Path(a.out)
    out = json.loads(out_path.read_text()) if out_path.exists() else {"corpus_eligible": False, "results": {}}
    val = fast.verified_rows(SNAPSHOT, "validation")
    domains = fast.domain_map([*fast.verified_rows(SNAPSHOT, "train"), *val])
    pairs = local = None
    for label, (ck, sha) in models.items():
        t0 = time.time()
        rina = Rina.from_paths(ck, TOKENIZER, SNAPSHOT_ID, expected_sha256=sha)
        if pairs is None:
            dom = {d["source_id"]: domains[d["source_id"]] for d in val}
            pairs = cap.coherence_pairs(val, rina.tok, dom)
            local = cap.local_pairs(val, rina.tok, dom)
        before = rina.info["weights_sha256"]
        res = cap.evaluate(rina, pairs, a.samples, local)
        res |= {"checkpoint": str(ck), "sha256": sha, "weights_unchanged": weights_sha256(rina.model) == before,
                "coherence_pairs": [[p["a"], p["b"]] for p in pairs], "local_documents": [p["a"] for p in local], "seconds": round(time.time() - t0, 1)}  # fmt: skip
        out["results"][label] = res
        print(json.dumps({label: {"coherence": res["coherence"]["accuracy"], "local": res["local_coherence"]["accuracy"], "knowledge": res["knowledge"]["accuracy"],
                                  "code_pass1": res["code"]["pass_at_1_greedy"], "code_passk": res["code"]["pass_at_k_sampled"]}}), flush=True)  # fmt: skip
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
