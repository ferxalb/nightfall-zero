# ruff: noqa: E501
"""F3 evaluation module: test-only tensors/strings on a tiny CPU model. Nothing here is corpus data."""

import pytest

from tests.torchgate import require_torch

torch = require_torch()

from rina.architecture.config import FoundationConfig  # noqa: E402
from rina.architecture.foundation import Foundation  # noqa: E402
from rina.data.learning.packing import Packed  # noqa: E402
from rina.training import f3_eval as ev  # noqa: E402

T, VOCAB = 512, 64


class _Sp:
    def unk_id(self):
        return 0

    def id_to_piece(self, i):
        return ["<unk>", "<pad>", "▁the", "ing", "7", ".", "<0x0A>", "<0xE2>"][i % 8]


class _Tok:
    pad_id, sp = 1, _Sp()

    def encode(self, text):
        return [(ord(c) % (VOCAB - 3)) + 3 for c in text]

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


class _EvalSet:
    def __init__(self, rows, domain_names, rows_domain):
        self.batches, self.domain_names, self.rows_domain = rows, domain_names, rows_domain


def _model(seed=0, loops=2):
    torch.manual_seed(seed)
    cfg = FoundationConfig(vocab=VOCAB, width=32, heads=2, experts=4, hidden=48, rank=4, loops=loops, chunk_size=16)
    model = Foundation(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _rows(n=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for r in range(n):
        ids = torch.randint(3, VOCAB, (T,), generator=g).tolist()
        reset = [False] * T
        reset[0] = reset[300 + r] = True  # a document boundary inside the row
        rows.append(
            Packed(
                ids,
                [True] * T,
                reset,
                [{"source_id": "a", "start": 0, "end": 300 + r}, {"source_id": "b", "start": 300 + r, "end": T}],
                0,
            )
        )
    return rows


def _eval_set(rows):
    rd = []
    for p in rows:
        row = [0 if t + 1 < p.provenance[1]["start"] else 1 for t in range(T)]
        row = [(-1 if p.reset[t + 1] else row[t]) if t < T - 1 else -1 for t in range(T)]
        rd.append(torch.tensor(row))
    return _EvalSet(rows, ["alpha", "beta"], rd)


def test_piece_categories():
    c = ev.piece_category
    assert c("▁the") == "word_start" and c("ing") == "word_continuation" and c("2025") == "digit"
    assert c(".") == "punctuation_symbol" and c("▁") == "whitespace_newline" and c("<0x0A>") == "whitespace_newline"
    assert c("<0xE2>") == "byte_or_special" and c("<unk>") == "byte_or_special"


def test_contexts_resets_and_equivalences():
    model, rows = _model(), _rows()
    es = _eval_set(rows)
    rd = ev.RowDomains(es)
    full, fixed = ev.full_row_logits_ce(model, rows, rd, "cpu", batch_size=2)
    assert full.summary(rd.names)["targets"] > fixed.summary(rd.names)["targets"] > 0
    c512 = ev.context_ce(model, rows, rd, "cpu", 512, batch_size=2).summary(rd.names)
    assert c512["targets"] == fixed.summary(rd.names)["targets"]
    assert abs(c512["ce"] - fixed.summary(rd.names)["ce"]) < 1e-4  # same target positions, same context
    short = ev.context_ce(model, rows, rd, "cpu", 8, batch_size=2).summary(rd.names)
    assert short["targets"] == c512["targets"]  # identical target positions for every context length
    study = ev.reset_study(model, rows, rd, "cpu", batch_size=2)
    assert study["equivalence_ok"], study["reset_vs_truncated_forward_max_abs_logit_diff"]
    near, far = study["buckets"]["1-8"], study["buckets"]["129-255"]
    assert (
        near["intact"]["targets"] == near["reset"]["targets"] > 0
        and far["intact"]["targets"] == far["reset"]["targets"] > 0
    )


def test_ablation_is_diagnostic_and_non_destructive():
    model, rows = _model(), _rows(2)
    es = _eval_set(rows)
    rd = ev.RowDomains(es)
    before = ev.weights_sha256(model)
    # plastic_b is zero-initialised, so zeroing it must change nothing on an untrained model (control of the control)
    assert ev.ablation_study(model, rows, rd, "cpu", 2)["zero"]["ce"] == pytest.approx(
        ev.ablation_study(model, rows, rd, "cpu", 2)["intact"]["ce"], abs=1e-6
    )  # noqa: E501
    with torch.no_grad():
        for e in model.experts:
            e.plastic_b.weight.normal_(0, 0.5)
    mid = ev.weights_sha256(model)
    out = ev.ablation_study(model, rows, rd, "cpu", 2)
    assert out["zero"]["ce"] != pytest.approx(out["intact"]["ce"], abs=1e-4)
    assert ev.weights_sha256(model) == mid != before  # the evaluated model itself is never modified
    assert ev.plastic_magnitudes(model)["mean_plastic_b_over_stable"] > 0


def test_routing_counts_and_incremental_equals_full():
    model, rows = _model(), _rows(2)
    es = _eval_set(rows)
    doms = [ev.token_domains(p, {"a": "alpha", "b": "beta"}, es.domain_names) for p in rows]
    out = ev.routing_study(model, rows, doms, ev.category_table(_Tok(), VOCAB), "cpu", 2, batch_size=2)
    assert out["tokens"] == 2 * T and len(out["by_loop"]) == 2
    assert sum(out["by_loop"][0]["load"]) == pytest.approx(1.0)
    assert (
        0.0 <= out["by_loop"][1]["normalized_entropy"] <= 1.0
        and 0.0 <= out["loop0_to_loop1_same_expert_fraction"] <= 1.0
    )
    assert ev.incremental_matches_full(model, rows, "cpu", tokens=48)["ok"]


def test_generation_reproducible_and_latency_state_constant():
    model, rows = _model(), _rows(1)
    tok = _Tok()
    prompts = [
        {"domain": "alpha", "document_id": "d", "prompt_ids": rows[0].ids[:32], "reference_ids": rows[0].ids[32:96]}
    ]
    gen = ev.generation_study(model, prompts, tok, "cpu")
    assert gen["reproducible_two_runs"] and gen["corpus_eligible"] is False
    assert len(gen["items"][0]["generated_ids"]) == ev.GEN_NEW_TOKENS and not {0, 1} & set(
        gen["items"][0]["generated_ids"]
    )
    lat = ev.latency_study(model, "cpu", decode_steps=4, warmup=1, prefill_batches=(1,), prefill_lengths=(8, 64))
    sizes = {v["state_bytes_per_sequence"] for v in lat["prefill"].values()}
    assert sizes == {lat["recurrent_state_bytes_per_sequence"]}  # state memory does not grow with context length


def test_full_protocol_gates_on_tiny_model():
    model, rows = _model(), _rows(2)
    es = _eval_set(rows)
    docs = [{"document_id": f"v{i}", "source_id": s, "text": "x" * 400} for i, s in enumerate("abab")]
    out = ev.evaluate_checkpoint(model, es, _Tok(), docs, {"a": "alpha", "b": "beta"}, "cpu")
    assert out["gates_ok"], out["gates"]
    assert out["gates"]["test_split_read"] is False and set(out["contexts"]) == {"8", "32", "128", "512"}


def test_paired_report_across_three_checkpoints():
    from rina.training.f3_eval_report import paired_report

    rows = _rows(2)
    es = _eval_set(rows)
    docs = [{"document_id": f"v{i}", "source_id": s, "text": "x" * 400} for i, s in enumerate("abab")]
    results = {}
    for seed in (1, 2, 3):
        model = _model(seed)
        with torch.no_grad():
            for e in model.experts:
                e.plastic_b.weight.normal_(0, 0.3)
        results[seed] = ev.evaluate_checkpoint(model, es, _Tok(), docs, {"a": "alpha", "b": "beta"}, "cpu")
    rep = paired_report(results)
    assert set(rep["contexts_vs_512"]) == {"8-vs-512", "32-vs-512", "128-vs-512"}
    zero = rep["ablation_vs_intact"]["zero"]["overall_ce_diff"]
    assert len(zero["per_seed"]) == 3 and zero["sign"] in "+-mixed"
    lo, hi = rep["ablation_vs_intact"]["zero"]["overall_ce_diff"]["bootstrap_ci95_per_seed"]["1"]
    assert lo <= hi


def test_a_failing_stage_is_recorded_and_the_other_stages_still_run(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("simulated CUDA failure in one measurement")

    monkeypatch.setattr(ev, "latency_study", boom)
    model, rows = _model(), _rows(2)
    docs = [{"document_id": f"v{i}", "source_id": s, "text": "x" * 400} for i, s in enumerate("abab")]
    out = ev.evaluate_checkpoint(model, _eval_set(rows), _Tok(), docs, {"a": "alpha", "b": "beta"}, "cpu")
    assert not out["gates_ok"] and "latency" in out["stage_errors"] and out["latency"] is None
    assert out["ablation"] and out["routing"] and out["generation"]["reproducible_two_runs"]
