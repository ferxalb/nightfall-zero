"""Score blinded human ratings and unblind paired Genesis checkpoint comparisons.

Keep the result, ratings, key, and score reports outside the Git checkout. The
``score`` command never reads the key. ``unblind`` requires the hash of the
locked blinded-score report and refuses unresolved third-rater disagreements.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATING_SCHEMA = "rina-genesis27m-ratings-v1"
SCORE_SCHEMA = "rina-genesis27m-blinded-scores-v1"
UNBLINDED_SCHEMA = "rina-genesis27m-unblinded-scores-v1"
KEY_SCHEMA = "rina-genesis27m-blind-key-v1"
ROLES = ("base", "dialogue", "instruction")
CAPABILITIES = {
    "grammar",
    "sentence_continuation",
    "direct_qa",
    "basic_conversation",
    "instruction_following",
    "context_grounded",
    "factual_consistency",
    "simple_logic",
    "executable_programming",
    "multi_turn_retention",
}
DIFFICULTIES = (1, 2, 3)


def private_path(arg: str) -> Path:
    path = Path(arg).resolve()
    if path == ROOT or path.is_relative_to(ROOT):
        raise ValueError("sealed evaluation, ratings, keys, and reports must live outside the Git checkout")
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def write_new_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _result_index(results: dict) -> tuple[set[str], dict[tuple[str, str], dict]]:
    if results.get("complete") is not True or not results.get("suite_sha256"):
        raise ValueError("blind model results must be complete and bind the sealed suite digest")
    models = results.get("models")
    if not isinstance(models, dict) or len(models) != 3:
        raise ValueError("expected exactly three blinded checkpoint outputs")
    labels = set(models)
    expected: dict[tuple[str, str], dict] = {}
    item_ids_by_label = {}
    for label, model in models.items():
        items = model.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError(f"blinded model {label} has no evaluation items")
        current = set()
        for item in items:
            item_id = item.get("id")
            capability, difficulty = item.get("capability"), item.get("difficulty")
            if not item_id or type(difficulty) is not int or not capability:
                raise ValueError(f"blinded model {label} has an invalid result row")
            if item_id in current:
                raise ValueError(f"blinded model {label} repeats item {item_id}")
            current.add(item_id)
            expected[label, item_id] = {"capability": capability, "difficulty": difficulty}
        item_ids_by_label[label] = current
    all_ids = set.union(*item_ids_by_label.values())
    if any(ids != all_ids for ids in item_ids_by_label.values()):
        raise ValueError("all blinded checkpoints must have the same evaluation item ids")
    observed_capabilities = {metadata["capability"] for metadata in expected.values()}
    if observed_capabilities != CAPABILITIES:
        raise ValueError("blinded results do not contain all registered human-language capabilities")
    counts = defaultdict(int)
    reference_label = next(iter(labels))
    for item_id in all_ids:
        metadata = expected[reference_label, item_id]
        counts[metadata["capability"], metadata["difficulty"]] += 1
    undersized = [
        f"{capability}:difficulty-{difficulty}={counts[capability, difficulty]}"
        for capability in CAPABILITIES
        for difficulty in DIFFICULTIES
        if counts[capability, difficulty] < 10
    ]
    if undersized:
        raise ValueError(f"blinded results need at least 10 outputs per capability and difficulty: {undersized}")
    for item_id in all_ids:
        metadata = {tuple(sorted(expected[label, item_id].items())) for label in labels}
        if len(metadata) != 1:
            raise ValueError(f"capability/difficulty metadata differs between checkpoints for {item_id}")
    return labels, expected


def _load_ratings(
    rating_docs: list[tuple[dict, str]], labels: set[str], expected: dict, suite_sha256: str, results_sha256: str
):
    rater_ids: set[str] = set()
    primary_ids = []
    adjudicator_ids = []
    scores: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    rating_digests = []
    for doc, digest in rating_docs:
        if (
            doc.get("schema") != RATING_SCHEMA
            or doc.get("suite_sha256") != suite_sha256
            or doc.get("results_sha256") != results_sha256
        ):
            raise ValueError("rater file schema or suite/results digest does not match the blinded results")
        rater_id, role = doc.get("rater_id"), doc.get("rater_role")
        if not isinstance(rater_id, str) or not rater_id.strip() or rater_id in rater_ids:
            raise ValueError("rater ids must be nonempty and unique")
        if role not in {"primary", "adjudicator"}:
            raise ValueError("rater_role must be primary or adjudicator")
        rater_ids.add(rater_id)
        (primary_ids if role == "primary" else adjudicator_ids).append(rater_id)
        rating_digests.append({"rater_id": rater_id, "sha256": digest})
        rows = doc.get("ratings")
        if not isinstance(rows, list):
            raise ValueError(f"rater {rater_id} must provide a ratings list")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"rater {rater_id} has a non-object rating")
            pair = (row.get("model_label"), row.get("item_id"))
            score = row.get("score")
            if pair not in expected or type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f"rater {rater_id} supplied an unknown result or a score outside 1..5")
            if pair in seen:
                raise ValueError(f"rater {rater_id} repeated {pair}")
            seen.add(pair)
            scores[pair][rater_id] = score
        if role == "primary" and seen != set(expected):
            missing = len(set(expected) - seen)
            extra = len(seen - set(expected))
            raise ValueError(
                f"primary rater {rater_id} must score every blinded output (missing={missing}, extra={extra})"
            )
    if len(primary_ids) != 2 or len(adjudicator_ids) > 1:
        raise ValueError("provide exactly two primary raters and at most one targeted adjudicator")
    return primary_ids, adjudicator_ids, scores, rating_digests


def _weighted_kappa(left: list[int], right: list[int]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    n = len(left)
    left_counts = [sum(score == value for score in left) for value in range(1, 6)]
    right_counts = [sum(score == value for score in right) for value in range(1, 6)]

    def disagreement(a: int, b: int) -> float:
        return ((a - b) / 4) ** 2

    observed = sum(disagreement(a, b) for a, b in zip(left, right, strict=True)) / n
    expected = sum(
        (left_counts[a - 1] / n) * (right_counts[b - 1] / n) * disagreement(a, b)
        for a in range(1, 6)
        for b in range(1, 6)
    )
    return None if expected == 0 else 1 - observed / expected


def _ci95(values: list[float], *, seed: int, replicates: int = 4000) -> tuple[float, float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)  # noqa: S311 - reproducible bootstrap sampling, not a security token
    n = len(values)
    estimates = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(replicates))

    def quantile(probability: float) -> float:
        position = probability * (len(estimates) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        return estimates[lower] * (1 - weight) + estimates[upper] * weight

    return quantile(0.025), quantile(0.975)


def _summary_rows(item_scores: dict, *, seed: int) -> list[dict]:
    groups: dict[tuple[str, str, int | None], list[float]] = defaultdict(list)
    for label, items in item_scores.items():
        for row in items.values():
            groups[label, row["capability"], row["difficulty"]].append(row["mean_score"])
            groups[label, row["capability"], None].append(row["mean_score"])
    out = []
    group_keys = sorted(groups, key=lambda row: (row[0], row[1], -1 if row[2] is None else row[2]))
    for label, capability, difficulty in group_keys:
        values = groups[label, capability, difficulty]
        ci = _ci95(
            values, seed=seed ^ int(hashlib.sha256(f"{label}:{capability}:{difficulty}".encode()).hexdigest()[:8], 16)
        )
        out.append(
            {
                "model_label": label,
                "capability": capability,
                "difficulty": difficulty,
                "n_items": len(values),
                "mean_score_1_to_5": statistics.fmean(values),
                "ci95_low": ci[0] if ci else None,
                "ci95_high": ci[1] if ci else None,
            }
        )
    return out


def _automated_metrics(results: dict, *, seed: int) -> dict:
    report = {}
    for label, model in results["models"].items():
        grammar: dict[int, list[float]] = defaultdict(list)
        programming: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"greedy": [], "sampled": []})
        for row in model["items"]:
            if row["capability"] == "grammar":
                value = row.get("preferred_ranked_higher")
                if type(value) is not bool:
                    raise ValueError(f"grammar item {row['id']} is missing its pair-preference result")
                grammar[row["difficulty"]].append(float(value))
            elif row["capability"] == "executable_programming":
                code = row.get("automated_code_result")
                if not isinstance(code, dict) or type(code.get("greedy_pass")) is not bool:
                    raise ValueError(f"programming item {row['id']} is missing its sandbox result")
                if type(code.get("sampled_passes")) is not int:
                    raise ValueError(f"programming item {row['id']} is missing sampled sandbox passes")
                programming[row["difficulty"]]["greedy"].append(float(code["greedy_pass"]))
                programming[row["difficulty"]]["sampled"].append(float(code["sampled_passes"] > 0))
        code_result = model.get("executable_programming")
        if not isinstance(code_result, dict) or code_result.get("k") != 10:
            raise ValueError(f"blinded model {label} lacks the registered sampled pass@10 evaluation")

        def stats(values, key, model_label):
            ci = _ci95(
                values,
                seed=seed ^ int(hashlib.sha256(f"{model_label}:{key}".encode()).hexdigest()[:8], 16),
            )
            return {
                "n_items": len(values),
                "rate": statistics.fmean(values),
                "ci95_low": ci[0] if ci else None,
                "ci95_high": ci[1] if ci else None,
            }

        report[label] = {
            "grammar_pair_preference_by_difficulty": {
                difficulty: stats(values, f"grammar:{difficulty}", label)
                for difficulty, values in sorted(grammar.items())
            },
            "executable_programming_by_difficulty": {
                difficulty: {
                    "greedy_pass_at_1": stats(values["greedy"], f"code-greedy:{difficulty}", label),
                    "sampled_pass_at_10": stats(values["sampled"], f"code-sampled:{difficulty}", label),
                }
                for difficulty, values in sorted(programming.items())
            },
        }
    return report


def score_ratings(results: dict, rating_docs: list[tuple[dict, str]], results_sha256: str) -> dict:
    labels, expected = _result_index(results)
    primary_ids, adjudicator_ids, scores, rating_digests = _load_ratings(
        rating_docs, labels, expected, results["suite_sha256"], results_sha256
    )
    unresolved = []
    adjudicated = []
    item_scores: dict[str, dict[str, dict]] = {label: {} for label in labels}
    for (label, item_id), metadata in expected.items():
        primary = [scores[label, item_id][rater_id] for rater_id in primary_ids]
        extra = scores[label, item_id].get(adjudicator_ids[0]) if adjudicator_ids else None
        disagreement = abs(primary[0] - primary[1])
        if disagreement > 1 and extra is None:
            unresolved.append({"model_label": label, "item_id": item_id, "primary_scores": primary})
            continue
        if disagreement <= 1 and extra is not None:
            raise ValueError(
                f"adjudicator rating is only allowed when primary scores differ by more than one: {label}/{item_id}"
            )
        values = primary + ([extra] if extra is not None else [])
        if extra is not None:
            adjudicated.append({"model_label": label, "item_id": item_id})
        item_scores[label][item_id] = {
            **metadata,
            "mean_score": statistics.fmean(values),
            "rater_count": len(values),
        }
    if unresolved:
        examples = ", ".join(f"{row['model_label']}/{row['item_id']}" for row in unresolved[:5])
        raise ValueError(f"third-rater review required for {len(unresolved)} disagreements; examples: {examples}")

    primary_pair = primary_ids
    agreement = []
    for capability in sorted({meta["capability"] for meta in expected.values()}):
        pairs = [pair for pair in expected if expected[pair]["capability"] == capability]
        left = [scores[pair][primary_pair[0]] for pair in pairs]
        right = [scores[pair][primary_pair[1]] for pair in pairs]
        agreement.append(
            {
                "rater_ids": primary_pair,
                "capability": capability,
                "n_outputs": len(pairs),
                "quadratic_weighted_kappa": _weighted_kappa(left, right),
            }
        )
    all_pairs = list(expected)
    agreement.append(
        {
            "rater_ids": primary_pair,
            "capability": "all",
            "n_outputs": len(all_pairs),
            "quadratic_weighted_kappa": _weighted_kappa(
                [scores[pair][primary_pair[0]] for pair in all_pairs],
                [scores[pair][primary_pair[1]] for pair in all_pairs],
            ),
        }
    )
    seed = int(hashlib.sha256((results_sha256 + results["suite_sha256"]).encode()).hexdigest()[:8], 16)
    return {
        "schema": SCORE_SCHEMA,
        "suite_sha256": results["suite_sha256"],
        "results_sha256": results_sha256,
        "ratings_sha256": rating_digests,
        "locked": True,
        "primary_raters": primary_ids,
        "adjudicator_raters": adjudicator_ids,
        "adjudicated_output_count": len(adjudicated),
        "unresolved_disagreements": [],
        "item_scores_by_blinded_label": item_scores,
        "summary_by_capability_and_difficulty": _summary_rows(item_scores, seed=seed),
        "automated_metrics_by_blinded_label": _automated_metrics(results, seed=seed),
        "inter_rater_agreement": agreement,
        "bootstrap_seed": seed,
        "bootstrap_replicates": 4000,
    }


def unblind_scores(blind_score: dict, key: dict, blind_score_sha256: str) -> dict:
    if blind_score.get("schema") != SCORE_SCHEMA or blind_score.get("locked") is not True:
        raise ValueError("only a locked blinded-score report can be unblinded")
    if blind_score.get("unresolved_disagreements"):
        raise ValueError("cannot unblind while third-rater disagreements remain unresolved")
    if key.get("suite_sha256") != blind_score.get("suite_sha256"):
        raise ValueError("blind key and score report refer to different sealed suites")
    if key.get("results_sha256") != blind_score.get("results_sha256"):
        raise ValueError("blind key and score report refer to different blinded result files")
    blind_to_role = key.get("blind_to_role")
    items = blind_score.get("item_scores_by_blinded_label")
    if (
        key.get("schema") != KEY_SCHEMA
        or not isinstance(blind_to_role, dict)
        or set(blind_to_role.values()) != set(ROLES)
        or set(blind_to_role) != set(items)
    ):
        raise ValueError("blind key must map the three scored labels bijectively to base/dialogue/instruction")
    checkpoint_integrity = key.get("checkpoint_integrity_by_blinded_label")
    if not isinstance(checkpoint_integrity, dict) or set(checkpoint_integrity) != set(blind_to_role):
        raise ValueError("blind key must preserve checkpoint integrity data for all three blinded labels")
    for label, integrity in checkpoint_integrity.items():
        if not isinstance(integrity, dict) or any(
            not re.fullmatch(r"[0-9a-f]{64}", str(integrity.get(field, "")))
            for field in ("checkpoint_sha256", "model_weights_sha256", "tokenizer_manifest_sha256", "tokenizer_sha256")
        ):
            raise ValueError(f"blind key has invalid checkpoint integrity data for {label}")
    role_to_label = {role: label for label, role in blind_to_role.items()}
    capability_rows = blind_score["summary_by_capability_and_difficulty"]
    labels_by_role = {role: role_to_label[role] for role in ROLES}
    categories = sorted({row["capability"] for row in capability_rows})
    comparisons = []
    seed = blind_score["bootstrap_seed"]
    for from_role, to_role in itertools.combinations(ROLES, 2):
        left_items = items[labels_by_role[from_role]]
        right_items = items[labels_by_role[to_role]]
        for capability in categories:
            for difficulty in (None, 1, 2, 3):
                if difficulty is None:
                    ids = [item_id for item_id, row in left_items.items() if row["capability"] == capability]
                else:
                    ids = [
                        item_id
                        for item_id, row in left_items.items()
                        if row["capability"] == capability and row["difficulty"] == difficulty
                    ]
                differences = [
                    right_items[item_id]["mean_score"] - left_items[item_id]["mean_score"] for item_id in ids
                ]
                ci = _ci95(
                    differences,
                    seed=seed
                    ^ int(
                        hashlib.sha256(f"{from_role}:{to_role}:{capability}:{difficulty}".encode()).hexdigest()[:8], 16
                    ),
                )
                comparisons.append(
                    {
                        "from_role": from_role,
                        "to_role": to_role,
                        "capability": capability,
                        "difficulty": difficulty,
                        "n_paired_items": len(differences),
                        "mean_score_delta_to_minus_from": statistics.fmean(differences) if differences else None,
                        "ci95_low": ci[0] if ci else None,
                        "ci95_high": ci[1] if ci else None,
                    }
                )
    return {
        "schema": UNBLINDED_SCHEMA,
        "suite_sha256": blind_score["suite_sha256"],
        "blinded_score_sha256": blind_score_sha256,
        "results_sha256": blind_score["results_sha256"],
        "blind_to_role": blind_to_role,
        "checkpoint_integrity_by_role": {
            blind_to_role[label]: integrity for label, integrity in checkpoint_integrity.items()
        },
        "pairwise_checkpoint_differences": comparisons,
    }


def _score_command(args) -> None:
    result_doc = read_json(args.results)
    rating_docs = [(read_json(path), file_sha256(path)) for path in args.ratings]
    report = score_ratings(result_doc, rating_docs, file_sha256(args.results))
    write_new_json(args.out, report)


def _unblind_command(args) -> None:
    if file_sha256(args.blinded_score) != args.blinded_score_sha256:
        raise ValueError("locked blinded-score digest mismatch")
    blind_score = read_json(args.blinded_score)
    key = read_json(args.key)
    report = unblind_scores(blind_score, key, args.blinded_score_sha256)
    write_new_json(args.out, report)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="aggregate blinded ratings without reading the checkpoint key")
    score.add_argument("--results", type=private_path, required=True)
    score.add_argument("--ratings", type=private_path, action="append", required=True)
    score.add_argument("--out", type=private_path, required=True)
    unblind = sub.add_parser("unblind", help="compute paired checkpoint differences after scoring is locked")
    unblind.add_argument("--blinded-score", type=private_path, required=True)
    unblind.add_argument("--blinded-score-sha256", required=True)
    unblind.add_argument("--key", type=private_path, required=True)
    unblind.add_argument("--out", type=private_path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        _score_command(args)
    else:
        _unblind_command(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
