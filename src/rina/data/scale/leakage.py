"""Train/held-out 13-gram leakage analysis that separates shared boilerplate from substantive content sharing.

A 13-gram is *boilerplate* when it occurs in at least ``BOILER_DF`` distinct review-eligible documents (templated statutory or
documentation phrasing, licence/legal notices). A 13-gram shared with train but occurring in fewer documents is *specific*: the
held-out document shares that passage with a few train documents only, which is the pattern of copied or derived content.
Both thresholds are conventions reported with the result, not findings. Disk-backed (sqlite): bounded memory.
"""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

BOILER_DF = 5  # >= 5 distinct documents containing the same 13-gram => boilerplate (convention)
MATERIAL_SPECIFIC = (
    0.05  # >= 5 % of a held-out document's 13-grams are specific-shared with train => material (convention)
)


class DocGrams:
    """(gram, doc-index) pairs on disk, queried per held-out document."""

    def __init__(self, path: Path) -> None:
        Path(path).unlink(missing_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE dg (h INTEGER, d INTEGER)")
        self.names: list[str] = []

    def add(self, name: str, grams: set[int]) -> int:
        i = len(self.names)
        self.names.append(name)
        self.db.executemany("INSERT INTO dg VALUES (?,?)", ((h, i) for h in grams))
        return i

    def index(self) -> None:
        self.db.execute("CREATE INDEX dg_h ON dg(h)")
        self.db.commit()

    def holders(self, grams: set[int]) -> dict[int, set[int]]:
        out: dict[int, set[int]] = defaultdict(set)
        hs = list(grams)
        for i in range(0, len(hs), 900):
            chunk = hs[i : i + 900]
            sql = "SELECT h, d FROM dg WHERE h IN (" + ",".join("?" * len(chunk)) + ")"  # noqa: S608 - placeholders only
            for h, d in self.db.execute(sql, chunk):
                out[h].add(d)
        return out


def analyze(
    docs: list[tuple[str, str, set[int]]],  # (doc_id, split, grams) streamed by the caller in any order
    work: Path,
    log: Callable[[str], None] = lambda m: None,
) -> list[dict]:
    """One record per validation/test document: how its 13-grams are shared with train, split into boilerplate/specific."""
    store = DocGrams(work)
    split_of: dict[int, str] = {}
    held: list[tuple[int, str, set[int]]] = []
    for name, split, grams in docs:
        i = store.add(name, grams)
        split_of[i] = split
        if split in ("validation", "test"):
            held.append((i, name, grams))
    store.index()
    log(f"indexed {len(store.names)} documents; analysing {len(held)} held-out")
    out = []
    for i, name, grams in sorted(held, key=lambda t: t[1]):
        if not grams:
            continue
        holders = store.holders(grams)
        total = boiler = specific = 0
        per_train: Counter[int] = Counter()
        for _h, ds in holders.items():
            train_ds = {d for d in ds if split_of[d] == "train"}
            if not train_ds:
                continue
            total += 1
            if len(ds) >= BOILER_DF:
                boiler += 1
            else:
                specific += 1
                for d in train_ds:
                    per_train[d] += 1
        top = [(store.names[d], n / len(grams)) for d, n in per_train.most_common(3)]
        out.append(
            {
                "document_id": name, "split": split_of[i], "grams": len(grams),
                "overlap_total": total / len(grams), "overlap_boilerplate": boiler / len(grams),
                "overlap_specific": specific / len(grams), "top_specific_train_docs": top,
                "material": specific / len(grams) >= MATERIAL_SPECIFIC,
            }
        )  # fmt: skip
    store.db.close()
    return out
