# ruff: noqa: E501
"""F5 pre-registered decision rules (research/f5/f5-preregistration.md, amendment 1). Torch-free; nothing here reads data.

Fixed BEFORE any F5 training. The owner's training authorization binds ``thresholds_digest()``. Every comparison is paired by
seed (3 seeds) at EQUAL training compute, at the end of each arm's own complete schedule (amendment 1, §A2).

    d_i = CE(arm X, seed i) - CE(reference, seed i)     (nats/token, validation; negative = X is better)
    m = mean(d), s = sample sd(d) (n - 1), se = s / sqrt(n), df = n - 1 = 2

One-sided tests with Student t (df = 2), whose quantile has the closed form t_p = (2p - 1) / sqrt(2 p (1 - p)):
  superiority      H0: Delta >= 0       t = -m / se            and m <= -MARGIN (practical relevance)
  inferiority      H0: Delta <= 0       t =  m / se            and m >= +MARGIN
  non-inferiority  H0: Delta >= MARGIN  t = (MARGIN - m) / se
  equivalence      TOST: both  (MARGIN - m)/se and (m + MARGIN)/se exceed t_{1-alpha}  (90% CI inside +-MARGIN)
The old rule (|Delta| <= max(0.01, 2 s)) is withdrawn: its band widened with the seed variance, so noisier results looked
MORE equivalent. Here a larger s makes equivalence harder.

The confirmatory family (CONFIRMATORY) is corrected with Holm at family-wise alpha = 0.05; everything else is exploratory and
reported at alpha = 0.05 without a claim.
"""

from __future__ import annotations

import hashlib
import json
import math

ALPHA = 0.05
MARGIN = 0.01  # nats/token
SEEDS = (20261210, 20261211, 20261212)
CONFIRMATORY = (
    # (name, arm X, reference, test)
    ("C1 elastic residual helps the ultra-thin core", "UT-128/384", "Thin-128", "superiority"),
    ("C2 structured interfaces cost no quality", "UT-128/384-SEI-r32", "UT-128/384", "noninferiority"),
    ("C3 elastic core helps the F1 core", "EC-256/512", "F1", "superiority"),
)
EXPLORATORY = (
    ("E1 regulation only (thin)", "HiNorm-128", "Thin-128", "superiority"),
    ("E2 widening beyond regulation (thin)", "UT-128/384", "HiNorm-128", "superiority"),
    ("E3 structured vs dense interfaces", "UT-128/384-SEI-r32", "UT-128/384", "equivalence"),
    ("E4 ultra-thin elastic vs F1", "UT-128/384", "F1", "superiority"),
    ("E5 structured ultra-thin vs F1", "UT-128/384-SEI-r32", "F1", "superiority"),
)


def t_quantile_df2(p: float) -> float:
    """Exact Student-t quantile for 2 degrees of freedom."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    return (2 * p - 1) / math.sqrt(2 * p * (1 - p))


def t_sf_df2(t: float) -> float:
    """Exact upper tail P(T > t) for 2 degrees of freedom (one-sided p-value)."""
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    return 0.5 * (1 - t / math.sqrt(2 + t * t))


def paired(x: list[float], ref: list[float]) -> dict:
    if len(x) != len(ref) or len(x) != len(SEEDS):
        raise ValueError(f"need exactly {len(SEEDS)} paired seeds")
    d = [a - b for a, b in zip(x, ref, strict=True)]
    if not all(math.isfinite(v) for v in d):
        raise ValueError("non-finite CE")
    n = len(d)
    m = sum(d) / n
    s = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1))
    return {"d": d, "mean": m, "sd": s, "se": s / math.sqrt(n), "n": n}


def _t(num: float, se: float) -> float:
    if se == 0.0:
        return math.inf if num > 0 else (-math.inf if num < 0 else 0.0)
    return num / se


def test(kind: str, st: dict) -> dict:
    """One-sided statistic and p-value for ``kind``; equivalence returns the larger of its two TOST p-values."""
    m, se = st["mean"], st["se"]
    if kind == "superiority":
        t = _t(-m, se)
        practical = m <= -MARGIN
    elif kind == "inferiority":
        t = _t(m, se)
        practical = m >= MARGIN
    elif kind == "noninferiority":
        t = _t(MARGIN - m, se)
        practical = True
    elif kind == "equivalence":
        t = min(_t(MARGIN - m, se), _t(m + MARGIN, se))
        practical = True
    else:
        raise ValueError(kind)
    return {"kind": kind, "t": t, "p": t_sf_df2(t), "practical": practical}


def holm(pvalues: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm step-down: reject in increasing p order while p_(k) <= alpha / (m - k)."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    reject = [False] * len(pvalues)
    for k, i in enumerate(order):
        if pvalues[i] > alpha / (len(pvalues) - k):
            break
        reject[i] = True
    return reject


def verdict(kind: str, significant: bool, practical: bool, st: dict) -> str:
    if significant and practical:
        return {"superiority": "supported", "noninferiority": "non-inferior", "equivalence": "equivalent",
                "inferiority": "worse"}[kind]  # fmt: skip
    if kind in ("superiority", "noninferiority", "equivalence"):  # report the opposite direction when it is clear
        worse = test("inferiority", st)
        if worse["p"] <= ALPHA and worse["practical"]:
            return "refuted (worse)"
    return "inconclusive"


def judge(ce: dict[str, list[float]]) -> dict:
    """``ce[arm]`` = end-of-schedule validation CE per seed (SEEDS order), every arm at the same training compute."""
    out = {"confirmatory": [], "exploratory": []}
    conf = [(n, x, r, k, paired(ce[x], ce[r])) for n, x, r, k in CONFIRMATORY]
    tests = [test(k, st) for *_, k, st in conf]
    rejects = holm([t["p"] for t in tests])
    for (n, x, r, k, st), t, rej in zip(conf, tests, rejects, strict=True):
        out["confirmatory"].append({"name": n, "arm": x, "reference": r, **st, **t, "holm_reject": rej,
                                    "verdict": verdict(k, rej, t["practical"], st)})  # fmt: skip
    for n, x, r, k in EXPLORATORY:
        st = paired(ce[x], ce[r])
        t = test(k, st)
        out["exploratory"].append({"name": n, "arm": x, "reference": r, **st, **t,
                                   "verdict": verdict(k, t["p"] <= ALPHA, t["practical"], st)})  # fmt: skip
    return out


def thresholds_digest() -> str:
    body = {"alpha": ALPHA, "margin": MARGIN, "seeds": SEEDS, "confirmatory": CONFIRMATORY, "exploratory": EXPLORATORY,
            "multiplicity": "holm over confirmatory", "df": 2, "comparison": "end of schedule at equal training compute"}  # fmt: skip
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
