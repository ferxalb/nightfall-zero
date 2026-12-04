# ruff: noqa: E501
"""F3 nucleus-sampling diagnostic: test-only tensors/strings on a tiny CPU model. Nothing here is corpus data."""

from tests.torchgate import require_torch

torch = require_torch()

from rina.training import f3_sampling as sm  # noqa: E402
from tests.unit.test_f3_eval import _model, _rows, _Tok  # noqa: E402


def test_top_p_truncation_keeps_nucleus_and_top_token():
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.04, 0.01]))
    p = sm.top_p_probs(logits, temperature=1.0, top_p=0.9)
    assert [int(i) for i in (p > 0).nonzero().flatten()] == [0, 1, 2]  # 0.5+0.3 < 0.9 <= 0.95 -> third token needed
    assert abs(float(p.sum()) - 1.0) < 1e-12
    assert (
        int(sm.top_p_probs(logits, 1.0, 1e-9).argmax()) == 0 and int((sm.top_p_probs(logits, 1.0, 1e-9) > 0).sum()) == 1
    )
    assert float(sm.top_p_probs(logits, 0.8, 0.95).max()) > float(
        sm.top_p_probs(logits, 1.0, 0.95).max()
    )  # lower T sharpens


def test_sampling_is_reproducible_seed_dependent_and_bans_pad_unk():
    model, rows, tok = _model(), _rows(1), _Tok()
    prompts = [
        {"domain": "alpha", "document_id": "d1", "prompt_ids": rows[0].ids[:32], "reference_ids": rows[0].ids[32:96]}
    ]
    a = sm.sampling_study(model, prompts, tok, "cpu", seeds=(1, 2), new_tokens=20)
    b = sm.sampling_study(model, prompts, tok, "cpu", seeds=(1, 2), new_tokens=20)
    assert a["reproducible_two_runs"] and a["corpus_eligible"] is False and a["samples"] == 2
    assert [i["generated_ids"] for i in a["items"]] == [i["generated_ids"] for i in b["items"]]
    assert a["items"][0]["generated_ids"] != a["items"][1]["generated_ids"]
    assert not {0, 1} & {t for i in a["items"] for t in i["generated_ids"]}
    assert sm.aggregate(a)["alpha"]["samples"] == 2


def test_rating_sheet_is_blind_and_complete():
    units = [
        {
            "arm": f"a{i % 3}",
            "mode": "nucleus",
            "seed": i,
            "document_id": f"d{i}",
            "domain": "x",
            "prompt_text": "p",
            "generated_text": f"t{i}",
        }
        for i in range(9)
    ]
    sheet, key = sm.rating_sheet(units)
    assert len(sheet) == len(key) == 9 and {r["item"] for r in sheet} == set(key)
    assert all(r["fluency"] is None and "arm" not in r and "seed" not in r for r in sheet)
    assert sm.rating_sheet(units)[0] == sheet  # seeded shuffle is deterministic
