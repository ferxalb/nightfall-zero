# ruff: noqa: E501
"""F3-B1 continuation: deterministic new-versus-old row sampling plan and supervised-exposure accounting (protocol: research/f3b/continuation-protocol.md).

Pure Python (no torch): the plan is a function of (pool sizes, updates, batch composition, seed) only, so it can be fixed, hashed and audited before
any paid job. Pools are lists of packed rows; each pool is traversed in seeded permutations (an epoch of a pool is a full permutation; a row is not repeated
inside its pool epoch). Duplicated exposure is never counted as unique.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator

MIX_ID = "f3b1-mix-v1"


def _perm(n: int, seed: int, pool: str, epoch: int) -> list[int]:
    h = hashlib.sha256(f"{MIX_ID}:{seed}:{pool}:{epoch}".encode()).hexdigest()
    order = list(range(n))
    random.Random(int(h[:15], 16)).shuffle(order)  # noqa: S311 - seeded sampling plan, not security
    return order


class _Cursor:
    def __init__(self, n: int, seed: int, pool: str) -> None:
        if n <= 0:
            raise ValueError(f"empty pool {pool}")
        self.n, self.seed, self.pool, self.epoch, self.pos = n, seed, pool, 0, 0
        self.order = _perm(n, seed, pool, 0)

    def take(self, k: int) -> list[int]:
        out = []
        for _ in range(k):
            if self.pos == self.n:
                self.epoch, self.pos = self.epoch + 1, 0
                self.order = _perm(self.n, self.seed, self.pool, self.epoch)
            out.append(self.order[self.pos])
            self.pos += 1
        return out


def spread_counts(total_new_rows: int, updates: int) -> list[int]:
    """Bresenham spread of ``total_new_rows`` new-pool rows over ``updates`` updates (each update gets floor or ceil of the mean; sums exactly)."""
    if total_new_rows < 0 or updates <= 0:
        raise ValueError("invalid spread")
    return [(total_new_rows * (t + 1)) // updates - (total_new_rows * t) // updates for t in range(updates)]


def plan(
    n_new: int,
    n_old: int,
    updates: int,
    seed: int,
    batch: int = 64,
    new_per_batch: int = 48,
    new_counts: list[int] | None = None,
) -> Iterator[tuple[list[int], list[int]]]:
    """Per update: (indices into the NEW pool, indices into the OLD pool). ``new_counts`` (length ``updates``) gives a per-update number of new rows
    (the rest of the batch is old); default = constant ``new_per_batch``. new_per_batch=0 and no counts -> old only."""
    if new_counts is not None and len(new_counts) != updates:
        raise ValueError("new_counts must have one entry per update")
    counts = new_counts if new_counts is not None else [new_per_batch] * updates
    if any(not 0 <= c <= batch for c in counts):
        raise ValueError("new rows per update must be within the batch")
    new = _Cursor(n_new, seed, "new") if any(counts) else None
    old = _Cursor(n_old, seed, "old") if any(c < batch for c in counts) else None
    for c in counts:
        yield (new.take(c) if new else [], old.take(batch - c) if old else [])


def plan_sha256(
    n_new: int,
    n_old: int,
    updates: int,
    seed: int,
    batch: int = 64,
    new_per_batch: int = 48,
    new_counts: list[int] | None = None,
) -> str:
    h = hashlib.sha256()
    for a, b in plan(n_new, n_old, updates, seed, batch, new_per_batch, new_counts):
        h.update(json.dumps([a, b]).encode())
    return h.hexdigest()


class ProtocolNotApplicable(ValueError):
    """The registered exposure bound cannot be honoured with this corpus size (never silently relaxed)."""


def cumulative_exposures(
    updates_plan, new_supervised: list[int], old_supervised: list[int]
) -> tuple[list[int], list[int]]:
    """Cumulative supervised exposure (new pool, old pool) after each update, from the ACTUAL per-row supervised counts."""
    cn, co, a, b = [], [], 0, 0
    for new_idx, old_idx in updates_plan:
        a += sum(new_supervised[i] for i in new_idx)
        b += sum(old_supervised[i] for i in old_idx)
        cn.append(a)
        co.append(b)
    return cn, co


def choose_updates(
    new_supervised: list[int],
    old_supervised: list[int],
    seed: int,
    max_new_passes: float = 2.0,
    cap: int = 1000,
    floor: int = 500,
    batch: int = 64,
    new_per_batch: int = 48,
) -> int:
    """Largest ``U <= cap`` whose REALIZED new-pool exposure (actual supervised counts of the drawn rows) is at most ``max_new_passes`` passes
    over the new pool. No floor override: if even ``floor`` updates would exceed the bound, the experiment is not applicable at this corpus size."""
    pool = sum(new_supervised)
    if pool <= 0:
        raise ProtocolNotApplicable("empty new pool")
    cn, _ = cumulative_exposures(
        plan(len(new_supervised), len(old_supervised), cap, seed, batch, new_per_batch), new_supervised, old_supervised
    )
    u = sum(1 for x in cn if x <= max_new_passes * pool)
    if u < floor:
        raise ProtocolNotApplicable(
            f"{floor} updates would expose the new pool {cn[floor - 1] / pool:.2f} passes (> {max_new_passes}); admitted new pool of {pool} supervised positions is too small"
        )
    return u


def match_updates(cumulative: list[int], target: int) -> tuple[int, int]:
    """Update count whose cumulative exposure is closest to ``target`` (ties -> fewer updates). Returns (updates, exposure)."""
    best = min(range(len(cumulative)), key=lambda t: (abs(cumulative[t] - target), t))
    return best + 1, cumulative[best]


def account(
    updates_plan,
    new_supervised: list[int],
    old_supervised: list[int],
    prior_lineage_exposures: int = 0,
    prior_unique_old: int | None = None,
) -> dict:
    """Exposure accounting for a finished plan. ``*_supervised[i]`` = supervised target positions of packed row i."""
    seen_new, seen_old, exp_new, exp_old, n = set(), set(), 0, 0, 0
    for a, b in updates_plan:
        n += 1
        exp_new += sum(new_supervised[i] for i in a)
        exp_old += sum(old_supervised[i] for i in b)
        seen_new.update(a)
        seen_old.update(b)
    uniq_new = sum(new_supervised[i] for i in seen_new)
    uniq_old = sum(old_supervised[i] for i in seen_old)
    pool_new, pool_old = sum(new_supervised), sum(old_supervised)
    return {
        "updates": n,
        "supervised_exposures_new": exp_new, "supervised_exposures_old": exp_old, "supervised_exposures_total": exp_new + exp_old,
        "unique_new_positions_seen": uniq_new, "unique_old_positions_seen": uniq_old,
        "repeated_new_exposures": exp_new - uniq_new, "repeated_old_exposures": exp_old - uniq_old,
        "passes_over_new_pool": exp_new / pool_new if pool_new else 0.0, "passes_over_old_pool": exp_old / pool_old if pool_old else 0.0,
        "new_pool_unique_positions": pool_new, "old_pool_unique_positions": pool_old,
        "lineage_cumulative_exposures": prior_lineage_exposures + exp_new + exp_old,
        "lineage_unique_positions_available": pool_new + (pool_old if prior_unique_old is None else prior_unique_old),
        "note": "unique = distinct packed rows drawn at least once; repeated exposure is never counted as unique",
    }  # fmt: skip
