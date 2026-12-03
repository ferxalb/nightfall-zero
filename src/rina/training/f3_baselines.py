"""F3 statistical baselines: unigram, Witten-Bell bigram and Witten-Bell trigram, fitted on the frozen TRAIN split only.

Extends the verified F2-RS01 baselines (``rs01_ngram``) without changing them. The trigram interpolates
p3(w|a,b) = l * c(a,b,w)/c(a,b) + (1-l) * p2(w|b) with l = c(a,b) / (c(a,b) + T(a,b)); an unseen (a,b) context or the
first target of a fragment (no previous token) falls back to the bigram. Smoothing alpha is tuned on held-out TRAIN
documents, never on validation. Positions are exactly the supervised positions of the Foundation objective, so CE and
bits/byte compare directly with neural arms. Results are reported overall and per source (each source has one domain);
the TEST split is never read here.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from rina.training.rs01_ngram import ALPHAS, SEED, VOCAB, NGram, pairs_of, split_documents


class Trigram(NGram):
    def __init__(self, documents, vocab=VOCAB):
        docs = [list(d) for d in documents]
        super().__init__(docs, vocab)
        self.tri, self.ctx2, self.types2 = Counter(), Counter(), Counter()
        for ids in docs:
            for a, b, w in zip(ids[:-2], ids[1:-1], ids[2:], strict=True):
                self.tri[(a, b, w)] += 1
        for (a, b, _), n in self.tri.items():
            self.ctx2[(a, b)] += n
            self.types2[(a, b)] += 1

    def p_trigram(self, a, b, w, alpha):
        base = self.p_bigram(b, w, alpha)
        if a is None:
            return base
        c = self.ctx2.get((a, b), 0)
        if c == 0:
            return base
        lam = c / (c + self.types2[(a, b)])
        return lam * self.tri.get((a, b, w), 0) / c + (1.0 - lam) * base

    def nll_triples(self, triples, alpha):
        return -sum(math.log(self.p_trigram(a, b, w, alpha)) for a, b, w in triples)


def supervised_triples(packed_rows):
    """(previous-previous | None, context, target, source_id) at the supervised positions of packed rows."""
    out = []
    for p in packed_rows:
        src = [None] * len(p.ids)
        for span in p.provenance:
            for t in range(span["start"], span["end"]):
                src[t] = span["source_id"]
        for t in range(len(p.ids) - 1):
            if p.valid[t] and p.valid[t + 1] and not p.reset[t + 1]:
                prev = p.ids[t - 1] if t >= 1 and p.valid[t - 1] and not p.reset[t] else None
                out.append((prev, p.ids[t], p.ids[t + 1], src[t + 1]))
    return out


def tune_trigram_alpha(fit_ids, tune_ids):
    model = Trigram(fit_ids)
    tri = [(a, b, w) for ids in tune_ids for a, b, w in zip([None, *ids[:-2]], ids[:-1], ids[1:], strict=True)]
    scores = {a: model.nll_triples(tri, a) / len(tri) for a in ALPHAS}
    return min(scores, key=lambda a: (scores[a], a)), scores


def _block(nll, targets, target_bytes):
    ce = nll / targets
    return {
        "ce": ce,
        "bits_per_byte": nll / (math.log(2) * target_bytes),
        "perplexity": math.exp(min(ce, 700)),
        "targets": targets,
    }


def run_f3_baselines(snapshot, tokenizer_dir, output, seq=512):
    """Fit on the frozen TRAIN split, evaluate on VALIDATION. Needs the optional sentencepiece tokenizer extra."""
    from rina.data.learning.packing import pack, rows
    from rina.data.learning.tokenizer import Tokenizer

    train, validation = rows(snapshot, "train"), rows(snapshot, "validation")
    if {r["document_id"] for r in train} & {r["document_id"] for r in validation}:
        raise ValueError("train/validation isolation violated")
    tok = Tokenizer(tokenizer_dir, snapshot)
    fit_docs, tune_docs = split_documents(train, SEED)
    enc = lambda docs: [tok.encode(d["text"]) for d in docs]  # noqa: E731
    fit_ids, tune_ids, train_ids = enc(fit_docs), enc(tune_docs), enc(train)
    alpha_tri, tri_scores = tune_trigram_alpha(fit_ids, tune_ids)
    uni = NGram(fit_ids)
    tune_pairs = pairs_of(tune_ids)
    alpha_uni = min(ALPHAS, key=lambda a: (uni.nll_sum(tune_pairs, "unigram", a), a))
    alpha_bi = min(ALPHAS, key=lambda a: (uni.nll_sum(tune_pairs, "bigram", a), a))
    final = Trigram(train_ids)
    val_rows = list(pack(validation, tok, seq))
    triples = supervised_triples(val_rows)
    nbytes_total = sum(p.target_bytes for p in val_rows)
    models = {
        "uniform": lambda t: -math.log(1.0 / VOCAB),
        "unigram": lambda t: -math.log(final.p_unigram(t[2], alpha_uni)),
        "bigram": lambda t: -math.log(final.p_bigram(t[1], t[2], alpha_bi)),
        "trigram": lambda t: -math.log(final.p_trigram(t[0], t[1], t[2], alpha_tri)),
    }
    unseen = sum(t[0] is not None and (t[0], t[1]) not in final.ctx2 for t in triples) / len(triples)
    result = {
        "protocol": "unigram add-a, Witten-Bell bigram/trigram; a tuned on held-out TRAIN documents; TRAIN only",
        "chosen_alpha": {"unigram": alpha_uni, "bigram": alpha_bi, "trigram": alpha_tri},
        "trigram_tuning_ce_by_alpha": {str(a): s for a, s in tri_scores.items()},
        "train_documents": len(train),
        "validation_documents": len(validation),
        "validation": {},
        "validation_by_source_ce": {},
        "validation_unseen_trigram_context_fraction": unseen,
        "test_split_read": False,
    }  # fmt: skip
    for name, fn in models.items():
        nll = sum(fn(t) for t in triples)
        # bits/byte uses the byte attribution of the packed rows (same denominator as the neural evaluator)
        result["validation"][name] = _block(nll, len(triples), nbytes_total)
        by: dict = {}
        for t in triples:
            by.setdefault(t[3], []).append(fn(t))
        result["validation_by_source_ce"][name] = {k: sum(v) / len(v) for k, v in sorted(by.items())}
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result
