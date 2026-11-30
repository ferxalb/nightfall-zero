"""LEGACY v1 manifest checker, kept for compatibility. Prefer the snapshot verifier:

python -m rina.data.cli verify-snapshot data/snapshots/<corpus_version>
"""

import hashlib
import json
import sys
from pathlib import Path

root = Path.cwd().resolve()
if len(sys.argv) != 2:
    sys.exit("usage: validate_corpus.py <manifest.jsonl>")
manifest = Path(sys.argv[1])
if not manifest.is_file():
    sys.exit(f"manifest not found: {manifest} (approved corpus size is 0 until documents are reviewed and approved)")
seen = set()
count = 0
for line in manifest.read_text().splitlines():
    if not line.strip():
        continue
    d = json.loads(line)
    required = ("source_url", "revision", "license", "reviewer", "sha256", "path", "split", "domain")
    if any(not isinstance(d.get(k), str) or not d[k].strip() for k in required):
        raise ValueError("Missing provenance metadata")
    if d.get("synthetic") is not False or d.get("approved") is not True:
        raise ValueError("Unapproved document or unknown origin")
    if d["split"] not in {"train", "validation", "test"}:
        raise ValueError("Invalid split")
    p = (root / d["path"]).resolve()
    if not p.is_relative_to(root / "data" / "curated"):
        raise ValueError("Path outside curated corpus")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != d["sha256"] or digest in seen:
        raise ValueError("Incorrect digest or duplicate document")
    seen.add(digest)
    count += 1
if not count:
    raise ValueError("Empty approved corpus")
print(f"Verified {count} manifest entries; human review and near-duplicate checks remain necessary.")
