from __future__ import annotations

import pytest
from scripts.rina_genesis27m_eval import CAPABILITIES
from scripts.rina_genesis27m_eval_scores import score_ratings, unblind_scores


def fixture_results():
    models = {}
    for label in ("model-1", "model-2", "model-3"):
        items = []
        for capability in sorted(CAPABILITIES):
            for difficulty in (1, 2, 3):
                for index in range(10):
                    items.append(
                        {
                            "id": f"{capability}-{difficulty}-{index}",
                            "capability": capability,
                            "difficulty": difficulty,
                            **({"preferred_ranked_higher": True} if capability == "grammar" else {}),
                            **(
                                {"automated_code_result": {"greedy_pass": True, "sampled_passes": 2}}
                                if capability == "executable_programming"
                                else {}
                            ),
                        }
                    )
        models[label] = {"items": items, "executable_programming": {"k": 10}}
    return {"complete": True, "suite_sha256": "s" * 64, "models": models}


def fixture_ratings(results, score_by_label=None):
    score_by_label = score_by_label or {"model-1": 4, "model-2": 3, "model-3": 5}
    docs = []
    for rater_id in ("rater-a", "rater-b"):
        rows = [
            {
                "model_label": label,
                "item_id": item["id"],
                "score": score_by_label[label],
            }
            for label, model in results["models"].items()
            for item in model["items"]
        ]
        docs.append(
            (
                {
                    "schema": "rina-genesis27m-ratings-v1",
                    "suite_sha256": results["suite_sha256"],
                    "results_sha256": "r" * 64,
                    "rater_id": rater_id,
                    "rater_role": "primary",
                    "ratings": rows,
                },
                rater_id,
            )
        )
    return docs


def fixture_key(results):
    labels = set(results["models"])
    return {
        "schema": "rina-genesis27m-blind-key-v1",
        "suite_sha256": results["suite_sha256"],
        "results_sha256": "r" * 64,
        "blind_to_role": {"model-1": "base", "model-2": "dialogue", "model-3": "instruction"},
        "checkpoint_integrity_by_blinded_label": {
            label: {
                "checkpoint_sha256": str(index) * 64,
                "model_weights_sha256": str(index + 1) * 64,
                "tokenizer_manifest_sha256": "a" * 64,
                "tokenizer_sha256": "b" * 64,
                "snapshot_id": "c" * 64,
            }
            for index, label in enumerate(sorted(labels), start=1)
        },
    }


def test_blinded_scoring_reports_by_capability_and_difficulty_then_unblinds_pairs():
    results = fixture_results()
    scores = score_ratings(results, fixture_ratings(results), "r" * 64)
    assert scores["locked"] is True
    assert scores["unresolved_disagreements"] == []
    assert len(scores["summary_by_capability_and_difficulty"]) == len(CAPABILITIES) * 3 * 4
    assert all(row["quadratic_weighted_kappa"] == 1.0 for row in scores["inter_rater_agreement"])
    assert (
        scores["automated_metrics_by_blinded_label"]["model-1"]["grammar_pair_preference_by_difficulty"][1]["rate"]
        == 1.0
    )
    assert (
        scores["automated_metrics_by_blinded_label"]["model-1"]["executable_programming_by_difficulty"][3][
            "sampled_pass_at_10"
        ]["rate"]
        == 1.0
    )

    key = fixture_key(results)
    unblinded = unblind_scores(scores, key, "b" * 64)
    assert set(unblinded["checkpoint_integrity_by_role"]) == {"base", "dialogue", "instruction"}
    delta = next(
        row
        for row in unblinded["pairwise_checkpoint_differences"]
        if row["from_role"] == "base"
        and row["to_role"] == "dialogue"
        and row["capability"] == "direct_qa"
        and row["difficulty"] == 1
    )
    assert delta["mean_score_delta_to_minus_from"] == -1.0
    assert delta["n_paired_items"] == 10


def test_blinded_scoring_requires_targeted_adjudication_for_large_disagreement():
    results = fixture_results()
    rating_docs = fixture_ratings(results)
    row = rating_docs[1][0]["ratings"][0]
    row["score"] = 2

    with pytest.raises(ValueError, match="third-rater review required"):
        score_ratings(results, rating_docs, "r" * 64)

    disputed_label, disputed_item = row["model_label"], row["item_id"]
    adjudicator = {
        "schema": "rina-genesis27m-ratings-v1",
        "suite_sha256": results["suite_sha256"],
        "results_sha256": "r" * 64,
        "rater_id": "rater-c",
        "rater_role": "adjudicator",
        "ratings": [{"model_label": disputed_label, "item_id": disputed_item, "score": 4}],
    }
    scores = score_ratings(results, rating_docs + [(adjudicator, "c" * 64)], "r" * 64)
    assert scores["adjudicated_output_count"] == 1


def test_key_cannot_unblind_a_different_suite():
    results = fixture_results()
    scores = score_ratings(results, fixture_ratings(results), "r" * 64)
    key = fixture_key(results)
    key["suite_sha256"] = "x" * 64

    with pytest.raises(ValueError, match="different sealed suites"):
        unblind_scores(scores, key, "b" * 64)
