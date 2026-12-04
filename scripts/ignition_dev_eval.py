"""Score the registered public development probes without exporting generated text."""

import json
import sys
import traceback
from pathlib import Path

from infra.modal.ignition_plan import PARENT_SHA, SNAPSHOT, TOKENIZER_MANIFEST_SHA256

from rina.inference import capability
from rina.inference.runtime import Rina


def main(workdir: Path, output: Path, lock_path: Path) -> None:
    lock = json.loads(lock_path.read_text())
    items, tasks, hashes = capability.load_items()
    result = {"suite": "public-development", **hashes, "checkpoints": {}}
    for role, digest in (("before", PARENT_SHA), ("after", lock["sha256"])):
        model = Rina.from_paths(
            workdir / role / "checkpoint.pt", workdir / "tokenizer", SNAPSHOT, expected_sha256=digest
        )
        if model.info["tokenizer_manifest_sha256"] != TOKENIZER_MANIFEST_SHA256:
            raise ValueError("unexpected tokenizer")
        knowledge = capability.knowledge(model, items)
        knowledge.pop("items", None)
        result["checkpoints"][role] = {"sha256": digest, "knowledge": knowledge}
        output.write_text(json.dumps(result, indent=2) + "\n")
        try:
            code = capability.code(model, tasks)
        except RuntimeError as exc:
            result["checkpoints"][role]["code_status"] = str(exc)
        else:
            result["checkpoints"][role]["code"] = {k: v for k, v in code.items() if k != "tasks"}
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    output = Path(sys.argv[2])
    try:
        main(Path(sys.argv[1]), output, Path(sys.argv[3]))
    except Exception as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        output.with_name("ignition-dev-error.json").write_text(
            json.dumps(
                {
                    "error_type": type(exc).__name__,
                    "frames": [[Path(frame.filename).name, frame.lineno, frame.name] for frame in frames],
                },
                indent=2,
            )
            + "\n"
        )
        raise
