"""F2-RS01 infrastructure and baseline tests: no torch needed (CI additionally needs the cloud extra for modal)."""

import copy
import math
from types import SimpleNamespace

import pytest
from infra.modal.plan import GPU_ID_A100_80GB
from infra.modal.rs01_plan import (
    ACTION,
    ALL_ARMS,
    OWNER,
    PLANS,
    SPEND_LIMIT_USD,
    expected_total_usd,
    plan_digests,
    require_plan_approval,
    worst_case_total_usd,
)

from rina.training.rs01_ngram import (
    ALPHAS,
    NGram,
    pairs_of,
    split_documents,
    supervised_pairs,
    tune_alpha,
)

APPROVAL = {
    "action": ACTION,
    "owner": OWNER,
    "approver": "owner chat authorization",
    "spend_limit_usd": "2.00",
    "plans": plan_digests(),
}


def test_whole_matrix_fits_the_authorized_limit_in_the_worst_case():
    assert worst_case_total_usd() <= float(SPEND_LIMIT_USD)
    assert expected_total_usd() < worst_case_total_usd()
    assert len(ALL_ARMS) == 10 and len(set(ALL_ARMS)) == 10


def test_gpu_plans_are_a100_80gb_only_and_cpu_plans_have_no_gpu():
    for key, plan in PLANS.items():
        plan.validate()
        if plan.kind == "gpu":
            assert plan.gpu == GPU_ID_A100_80GB and plan.gpu_count == 1
        else:
            assert plan.gpu is None and plan.gpu_count == 0, key


def test_authorization_binds_exact_plans_owner_and_limit():
    for key in PLANS:
        require_plan_approval(key, APPROVAL)
    for field, value in (
        ("action", "f2-dynamics"),
        ("owner", "someone"),
        ("spend_limit_usd", "3.00"),
        ("approver", " "),
    ):
        with pytest.raises(PermissionError):
            require_plan_approval("tier1", {**APPROVAL, field: value})
    wrong = copy.deepcopy(APPROVAL)
    wrong["plans"]["tier2"] = "0" * 64
    with pytest.raises(PermissionError):
        require_plan_approval("tier2", wrong)


def test_result_serialization_converts_str_subclasses_explicitly():
    pytest.importorskip("modal")
    from infra.modal.rs01 import jsonable, serialize_result

    class TorchVersionLike(
        str
    ):  # torch.torch_version.TorchVersion is a str subclass that cannot be unpickled on a host without torch
        pass

    text = serialize_result({"torch": TorchVersionLike("2.15.0+cu132"), "n": 3, "x": [1.5, None]})
    assert '"torch": "2.15.0+cu132"' in text
    assert type(jsonable(TorchVersionLike("a"))) is str
    with pytest.raises(ValueError):
        jsonable(float("nan"))
    with pytest.raises(TypeError):
        jsonable(object())


def test_ngram_models_are_proper_distributions():
    vocab = 12
    model = NGram([[1, 2, 3, 2, 3], [4, 2, 3, 5]], vocab=vocab)
    for alpha in ALPHAS:
        assert sum(model.p_unigram(w, alpha) for w in range(vocab)) == pytest.approx(1.0)
        for context in (2, 3, 11):  # seen contexts and an unseen one
            assert sum(model.p_bigram(context, w, alpha) for w in range(vocab)) == pytest.approx(1.0)
    pairs = pairs_of([[1, 2, 3, 2, 3]])
    assert pairs == [(1, 2), (2, 3), (3, 2), (2, 3)]
    nll = model.nll_sum(pairs, "bigram", 0.1)
    assert nll == pytest.approx(-sum(math.log(model.p_bigram(a, w, 0.1)) for a, w in pairs))
    # a bigram that has seen the context beats the unigram on a repeated pattern
    assert model.nll_sum([(2, 3)], "bigram", 0.1) < model.nll_sum([(2, 3)], "unigram", 0.1)


def test_supervised_pairs_follow_the_target_mask_and_split_is_deterministic():
    row = SimpleNamespace(
        ids=[5, 6, 7, 8, 9, 0], valid=[True] * 5 + [False], reset=[True, False, False, True, False, False]
    )
    assert supervised_pairs([row]) == [(5, 6), (6, 7), (8, 9)]  # no target across the reset at index 3 or into padding
    docs = [{"document_id": f"d{i}"} for i in range(30)]
    fit, tune = split_documents(docs)
    assert fit == split_documents(docs)[0] and len(tune) == math.ceil(30 * 0.10)
    assert not {d["document_id"] for d in fit} & {d["document_id"] for d in tune}
    chosen, scores = tune_alpha([[1, 2, 3, 2, 3, 2, 3]], [[2, 3, 2, 3]], "unigram")
    assert chosen in ALPHAS and set(scores) == set(ALPHAS)
