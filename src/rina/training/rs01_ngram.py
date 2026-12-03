"""F2-RS01 empirical n-gram baselines, fitted exclusively on the training split.

Pure Python (no torch). Targets are exactly the supervised positions of the Foundation objective (within-document
next-token pairs; a position supervises ids[t+1] iff valid[t], valid[t+1] and not reset[t+1]), so cross-entropy and
bits-per-byte are directly comparable with the neural arms on the same validation rows and byte attribution.

Models (vocabulary 8192, the same softmax support as the neural models):
  unigram: p(w) = (c(w) + a) / (N + a*V)                      add-a smoothing, a tuned on held-out TRAIN documents
  bigram : p(w|c) = lam_c * c(c,w)/c(c) + (1 - lam_c) * p_uni(w),  lam_c = c(c) / (c(c) + T(c))   (Witten-Bell
           interpolation: T(c) = number of distinct followers of c; unseen context -> p_uni). The only tuned value is
           the unigram smoothing a of the back-off distribution, also tuned on held-out TRAIN documents.
Validation data is never used for fitting or tuning.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

VOCAB = 8192
ALPHAS = (0.001, 0.01, 0.1, 0.5, 1.0)
TUNE_FRACTION = 0.10
SEED = 20261202


class NGram:
    def __init__(self, documents, vocab=VOCAB):
        self.vocab = vocab
        self.uni, self.big, self.ctx, self.types = Counter(), Counter(), Counter(), Counter()
        for ids in documents:
            for a, b in zip(ids[:-1], ids[1:], strict=True):
                self.uni[b] += 1
                self.big[(a, b)] += 1
        for (a, _), count in self.big.items():
            self.ctx[a] += count
            self.types[a] += 1
        self.total = sum(self.uni.values())

    def p_unigram(self, w, alpha):
        return (self.uni.get(w, 0) + alpha) / (self.total + alpha * self.vocab)

    def p_bigram(self, a, w, alpha):
        base = self.p_unigram(w, alpha)
        c = self.ctx.get(a, 0)
        if c == 0:
            return base
        lam = c / (c + self.types[a])
        return lam * self.big.get((a, w), 0) / c + (1.0 - lam) * base

    def nll_sum(self, pairs, kind, alpha):
        """Sum of -ln p over (context, target) pairs."""
        if kind == "unigram":
            return -sum(math.log(self.p_unigram(w, alpha)) for _, w in pairs)
        if kind == "bigram":
            return -sum(math.log(self.p_bigram(a, w, alpha)) for a, w in pairs)
        raise ValueError(kind)


def pairs_of(documents):
    return [(a, b) for ids in documents for a, b in zip(ids[:-1], ids[1:], strict=True)]


def supervised_pairs(packed_rows):
    """(context, target) pairs at the supervised positions of packed rows (Packed.ids/valid/reset)."""
    out = []
    for p in packed_rows:
        for t in range(len(p.ids) - 1):
            if p.valid[t] and p.valid[t + 1] and not p.reset[t + 1]:
                out.append((p.ids[t], p.ids[t + 1]))
    return out


def tune_alpha(fit_docs, tune_docs, kind):
    model = NGram(fit_docs)
    tune_pairs = pairs_of(tune_docs)
    scores = {a: model.nll_sum(tune_pairs, kind, a) / len(tune_pairs) for a in ALPHAS}
    return min(scores, key=lambda a: (scores[a], a)), scores


def split_documents(documents, seed=SEED, fraction=TUNE_FRACTION):
    """Deterministic fit/tune split of TRAIN documents (by hash of document id)."""
    ordered = sorted(documents, key=lambda r: hashlib.sha256(f"{seed}:ngram-tune:{r['document_id']}".encode()).digest())
    n_tune = max(1, math.ceil(len(ordered) * fraction))
    return ordered[n_tune:], ordered[:n_tune]


def report(model, pairs, target_bytes, kind, alpha):
    nll = model.nll_sum(pairs, kind, alpha)
    ce = nll / len(pairs)
    return {
        "ce": ce,
        "bits_per_byte": nll / (math.log(2) * target_bytes),
        "perplexity": math.exp(min(ce, 700)),
        "targets": len(pairs),
        "target_bytes": target_bytes,
    }


def run_baselines(snapshot, tokenizer_dir, output, seq=512):
    """Fit on the frozen TRAIN split, evaluate on VALIDATION (test split never read). Writes ``output`` (JSON)."""
    from rina.data.learning.packing import pack, rows
    from rina.data.learning.tokenizer import Tokenizer

    train, validation = rows(snapshot, "train"), rows(snapshot, "validation")
    if {r["document_id"] for r in train} & {r["document_id"] for r in validation}:
        raise ValueError("train/validation isolation violated")
    tok = Tokenizer(tokenizer_dir, snapshot)
    fit_docs, tune_docs = split_documents(train)
    encode = lambda docs: [tok.encode(d["text"]) for d in docs]  # noqa: E731
    fit_ids, tune_ids, train_ids = encode(fit_docs), encode(tune_docs), encode(train)
    chosen, tuning = {}, {}
    for kind in ("unigram", "bigram"):
        chosen[kind], scores = tune_alpha(fit_ids, tune_ids, kind)
        tuning[kind] = {str(a): s for a, s in scores.items()}
    final = NGram(train_ids)  # refit on the whole training split with the tuned smoothing
    val_rows = list(pack(validation, tok, seq))
    val_pairs, val_bytes = supervised_pairs(val_rows), sum(p.target_bytes for p in val_rows)
    train_rows = list(pack(train, tok, seq, SEED, 0))
    train_pairs, train_bytes = supervised_pairs(train_rows), sum(p.target_bytes for p in train_rows)
    uniform_nll = math.log(VOCAB)
    result = {
        "protocol": "unigram add-a and Witten-Bell bigram; a tuned on held-out TRAIN documents; fitted on TRAIN only",
        "fit_documents": len(fit_docs),
        "tune_documents": len(tune_docs),
        "train_documents": len(train),
        "validation_documents": len(validation),
        "chosen_alpha": chosen,
        "tuning_ce_by_alpha": tuning,
        "distinct_bigrams": len(final.big),
        "distinct_target_types": len(final.uni),
        "validation": {
            "uniform": {
                "ce": uniform_nll,
                "bits_per_byte": uniform_nll * len(val_pairs) / (math.log(2) * val_bytes),
                "targets": len(val_pairs),
                "target_bytes": val_bytes,
            },
            "unigram": report(final, val_pairs, val_bytes, "unigram", chosen["unigram"]),
            "bigram": report(final, val_pairs, val_bytes, "bigram", chosen["bigram"]),
        },
        "train_in_sample": {
            "unigram": report(final, train_pairs, train_bytes, "unigram", chosen["unigram"]),
            "bigram": report(final, train_pairs, train_bytes, "bigram", chosen["bigram"]),
        },
        "validation_unseen_context_fraction": sum(a not in final.ctx for a, _ in val_pairs) / len(val_pairs),
        "validation_unseen_bigram_fraction": sum((a, w) not in final.big for a, w in val_pairs) / len(val_pairs),
        "test_split_read": False,
    }
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result
