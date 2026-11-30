"""Write-once, content-addressed raw archive, quarantine, and acquisition log.

File names are derived only from SHA-256 digests, never from remote input, so
path traversal through URLs or headers is impossible by construction.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

_HEX = re.compile(r"^[0-9a-f]{64}$")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class AcquisitionRecord:
    source_id: str
    url: str
    final_url: str
    sha256: str
    size: int
    content_type: str
    retrieved_at: str  # ISO-8601 UTC
    revision: int  # 1-based count of distinct contents seen for this URL
    status: str  # "archived" | "quarantined"
    reason: str | None = None


class RawStore:
    """``root/raw/<ab>/<sha256>`` (immutable), ``root/quarantine/<sha256>.{bin,json}``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.raw_dir = self.root / "raw"
        self.quarantine_dir = self.root / "quarantine"
        self.log_path = self.root / "acquisitions.jsonl"
        for d in (self.raw_dir, self.quarantine_dir):
            d.mkdir(parents=True, exist_ok=True)

    def raw_path(self, digest: str) -> Path:
        if not _HEX.match(digest):
            raise ValueError("invalid digest")
        return self.raw_dir / digest[:2] / digest

    def _write_once(self, dest: Path, data: bytes) -> bool:
        """Atomically create ``dest`` read-only; return False if it already exists."""
        if dest.exists():
            if sha256_hex(dest.read_bytes()) != dest.stem.split(".")[0]:
                raise RuntimeError(f"existing archive {dest} is corrupt")
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o444)
            try:
                os.link(tmp, dest)  # fails if dest exists: no overwrite, ever
            except FileExistsError:
                return False
        finally:
            os.unlink(tmp)
        return True

    @contextmanager
    def _log_lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".log.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def records(self) -> list[AcquisitionRecord]:
        if not self.log_path.exists():
            return []
        return [
            AcquisitionRecord(**json.loads(line))
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def archive(
        self,
        *,
        source_id: str,
        url: str,
        final_url: str,
        data: bytes,
        content_type: str,
        retrieved_at: str,
        quarantine_reason: str | None = None,
    ) -> AcquisitionRecord:
        """Archive bytes (or quarantine them) and append a log record.

        Idempotent: re-acquiring identical content writes nothing new and
        returns the existing revision number.
        """
        digest = sha256_hex(data)
        with self._log_lock():
            prior = [r for r in self.records() if r.url == url and r.status == "archived"]
            seen = {r.sha256: r.revision for r in prior}
            if quarantine_reason is None:
                self._write_once(self.raw_path(digest), data)
                if digest in seen:
                    return next(r for r in prior if r.sha256 == digest)
                revision = len(seen) + 1
                status = "archived"
            else:
                self._write_once(self.quarantine_dir / f"{digest}.bin", data)
                meta = self.quarantine_dir / f"{digest}.json"
                meta.write_text(json.dumps({"url": url, "reason": quarantine_reason}, sort_keys=True))
                revision, status = 0, "quarantined"
            rec = AcquisitionRecord(
                source_id,
                url,
                final_url,
                digest,
                len(data),
                content_type,
                retrieved_at,
                revision,
                status,
                quarantine_reason,
            )
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rec), sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            return rec

    def verify(self) -> list[str]:
        """Return integrity problems for every archived file (empty = healthy)."""
        problems = []
        for p in self.raw_dir.glob("*/*"):
            if p.name.startswith(".tmp-"):
                continue
            if sha256_hex(p.read_bytes()) != p.name:
                problems.append(f"hash mismatch: {p}")
        for r in self.records():
            if r.status == "archived" and not self.raw_path(r.sha256).exists():
                problems.append(f"logged but missing: {r.sha256}")
        return problems
