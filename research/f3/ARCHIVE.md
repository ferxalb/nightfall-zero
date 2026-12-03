# F3 corpus archive (private, recoverable)

The raw store, extracted text and review artifacts under `data/f3/` are third-party licensed material and are **not in Git** (gitignored). A private, recoverable copy is stored as assets of a private claude.ai artifact (readable only by the owner; no paid infrastructure):

* Artifact: https://claude.ai/artifact/1o3gTcVy3iVv4ZoiCEEPaf (assets `f3-data-b64-part00.txt`, `…part01.txt`, `…part02.txt`: base64 text of one `tar.xz`, because the asset store accepts only text/media types, 20 MiB per asset).
* Contents of the tar: `data/f3/**` as of 2026-12-03 (raw store, quarantine, extracted text, candidate logs) excluding the sqlite scratch file; 4,785 files before this commit's re-processing.
* Recovery:
  ```
  cat f3-data-b64-part00.txt f3-data-b64-part01.txt f3-data-b64-part02.txt | base64 -d > f3-data.tar.xz
  sha256sum f3-data.tar.xz        # must equal the digest below
  tar -xJf f3-data.tar.xz         # recreates data/f3/ (run in the repository root)
  python scripts/f3_corpus.py ... # NOT needed: acquisition is not repeated
  ```
* Digests (SHA-256): `f3-data.tar.xz` = `305d0c259942ff8c9d1113fd89cbb2204db3f28421beed6c2512fe57bd210fda`; base64 text `f3-data.b64` = `75a1d3644ee82ecda49cbde022b2bbe09b878e576b2e2a29da0d96086d58cd03`; parts = `b9fb14062f22a6d57e6c3ec6d2b41ba9903c01f07dc1e07aea62f039ff2defe3`, `5a26d0646aebcba1270212625b7ffebafe2c6c115e5334a5394802415f08730d`, `ae4d9f1e52510ce68bdc1305cbc56c886c7e9597e839d29b1f6e0a7dc9da46ce`.
* Integrity after recovery: every raw object is content-addressed (file name = SHA-256) and listed with its URL in `corpus-20261203/acquisition-logs/*.jsonl`; `RawStore.verify()` recomputes them; extracted text is addressed by `text_sha256` in `candidates-processed.jsonl`.
* Limits: the artifact is private to its owner; sharing it exposes third-party licensed text, so its licences' attribution requirements travel with `candidates-processed.jsonl`. Deleting the artifact deletes the only copy besides the container disk; the pinned frames (PMC window frame, CPython commit, sitemap/OPF hashes, GovInfo frame) allow re-acquisition, which this work does not need.

## Frozen snapshot + tokenizer (added after owner approval)
Asset `f3-frozen-b64.txt` (artifact id 9508f2fd5d8424db1b178f7fa231f433, 15.7 MB base64 of `f3-frozen.tar.xz`; tar sha256 `d6d8e4e1b516f96b7c35f39640ff4bc8a217a8d55698474bc88bdcb818e6c029`, base64 sha256 `f4034e085cbacbf42db857bb17d3c73c32d7a5a68a5d651a6fd27a11bf2b585a`): `data/f3/snapshots/<id>/` and `data/f3/tokenizer-bpe8192/`. Recover: `base64 -d f3-frozen-b64.txt > f3-frozen.tar.xz && tar -C data/f3 -xJf f3-frozen.tar.xz`. The snapshot id is `1c148df3b0371eb44b7dd114f9bacc6a6bd43a634f259c20c6b29246357f20cb`.
