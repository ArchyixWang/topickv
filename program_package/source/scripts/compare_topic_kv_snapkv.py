"""Paired comparison of Topic-KV and matched-budget SnapKV outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any


TASKS = ("qasper", "multifieldqa_en", "2wikimqa", "hotpotqa")
PAIRS = (
    ("b32", "hybrid_rr_m4_b32", "snapkv_b32"),
    ("b64", "hybrid_rr_m4_b64", "snapkv_b64"),
)


def score(row: dict[str, Any]) -> float:
    return float(row.get("longbench_score", row.get("token_f1", 0.0)))


def bootstrap_ci(
    values: list[float], seed: int, samples: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        draws.append(
            statistics.mean(values[rng.randrange(len(values))] for _ in values)
        )
    draws.sort()
    return (
        draws[int(0.025 * (samples - 1))],
        draws[int(0.975 * (samples - 1))],
    )


def stratified_bootstrap_ci(
    values_by_task: list[list[float]], seed: int, samples: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        task_means = []
        for values in values_by_task:
            task_means.append(
                statistics.mean(values[rng.randrange(len(values))] for _ in values)
            )
        draws.append(statistics.mean(task_means))
    draws.sort()
    return (
        draws[int(0.025 * (samples - 1))],
        draws[int(0.975 * (samples - 1))],
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_archived_path(path_value: Any, task_dir: Path) -> Path:
    """Resolve a recorded remote path against a pulled task directory."""
    recorded = Path(str(path_value))
    if recorded.exists():
        return recorded
    return task_dir / recorded.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic-dir", type=Path, required=True)
    parser.add_argument("--snapkv-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()

    errors: list[str] = []
    task_results: list[dict[str, Any]] = []
    deltas_by_pair: dict[str, list[list[float]]] = {
        pair_name: [] for pair_name, _, _ in PAIRS
    }
    topic_means_by_pair: dict[str, list[float]] = {
        pair_name: [] for pair_name, _, _ in PAIRS
    }
    snapkv_means_by_pair: dict[str, list[float]] = {
        pair_name: [] for pair_name, _, _ in PAIRS
    }

    for task_index, task in enumerate(TASKS):
        topic_task_dir = args.topic_dir / task
        snapkv_task_dir = args.snapkv_dir / task
        topic_rows = json.loads(
            (topic_task_dir / "public_summary.json").read_text(encoding="utf-8")
        )
        snapkv_rows = json.loads(
            (snapkv_task_dir / "public_summary.json").read_text(encoding="utf-8")
        )
        topic_by_strategy: dict[str, dict[int, dict[str, Any]]] = {}
        snapkv_by_strategy: dict[str, dict[int, dict[str, Any]]] = {}
        for row in topic_rows:
            topic_by_strategy.setdefault(str(row["strategy"]), {})[
                int(row["source_index"])
            ] = row
        for row in snapkv_rows:
            snapkv_by_strategy.setdefault(str(row["strategy"]), {})[
                int(row["source_index"])
            ] = row

        for pair_index, (pair_name, topic_name, snapkv_name) in enumerate(PAIRS):
            topic_map = topic_by_strategy.get(topic_name, {})
            snapkv_map = snapkv_by_strategy.get(snapkv_name, {})
            if set(topic_map) != set(snapkv_map):
                errors.append(
                    f"{task}/{pair_name}: source sets differ: "
                    f"topic={sorted(topic_map)} snapkv={sorted(snapkv_map)}"
                )
                continue
            if len(topic_map) != 20:
                errors.append(
                    f"{task}/{pair_name}: expected 20 sources, found {len(topic_map)}"
                )
                continue

            deltas: list[float] = []
            topic_scores: list[float] = []
            snapkv_scores: list[float] = []
            for source_index in sorted(topic_map):
                topic_row = topic_map[source_index]
                snapkv_row = snapkv_map[source_index]
                if str(topic_row["sample_id"]) != str(snapkv_row["sample_id"]):
                    errors.append(
                        f"{task}/{pair_name}/{source_index}: sample id mismatch"
                    )
                if topic_row.get("answers") != snapkv_row.get("answers"):
                    errors.append(
                        f"{task}/{pair_name}/{source_index}: answers mismatch"
                    )
                topic_prompt = resolve_archived_path(
                    topic_row["prompt_file"], topic_task_dir
                )
                snapkv_prompt = resolve_archived_path(
                    snapkv_row["prompt_file"], snapkv_task_dir
                )
                if not topic_prompt.exists() or not snapkv_prompt.exists():
                    errors.append(
                        f"{task}/{pair_name}/{source_index}: prompt file missing"
                    )
                elif file_sha256(topic_prompt) != file_sha256(snapkv_prompt):
                    errors.append(
                        f"{task}/{pair_name}/{source_index}: prompt text mismatch"
                    )

                sample_idx = int(topic_row["sample_index"])
                run_meta = json.loads(
                    (
                        topic_task_dir
                        / f"sample{sample_idx:03d}__{topic_name}"
                        / "run_meta.json"
                    ).read_text(encoding="utf-8")
                )
                if int(run_meta["num_prompt_tokens"]) != int(
                    snapkv_row["prompt_tokens"]
                ):
                    errors.append(
                        f"{task}/{pair_name}/{source_index}: prompt token mismatch"
                    )
                topic_value = score(topic_row)
                snapkv_value = score(snapkv_row)
                topic_scores.append(topic_value)
                snapkv_scores.append(snapkv_value)
                deltas.append(topic_value - snapkv_value)

            ci_low, ci_high = bootstrap_ci(
                deltas,
                args.seed + task_index * 10 + pair_index,
                args.bootstrap_samples,
            )
            task_results.append(
                {
                    "task": task,
                    "budget": pair_name,
                    "n": len(deltas),
                    "topic_kv_mean_score": statistics.mean(topic_scores),
                    "snapkv_mean_score": statistics.mean(snapkv_scores),
                    "mean_paired_delta_topic_minus_snapkv": statistics.mean(deltas),
                    "paired_delta_ci95_low": ci_low,
                    "paired_delta_ci95_high": ci_high,
                    "topic_wins": sum(value > 1e-12 for value in deltas),
                    "ties": sum(abs(value) <= 1e-12 for value in deltas),
                    "topic_losses": sum(value < -1e-12 for value in deltas),
                }
            )
            deltas_by_pair[pair_name].append(deltas)
            topic_means_by_pair[pair_name].append(statistics.mean(topic_scores))
            snapkv_means_by_pair[pair_name].append(statistics.mean(snapkv_scores))

    overall_results: list[dict[str, Any]] = []
    for pair_index, (pair_name, _, _) in enumerate(PAIRS):
        task_deltas = deltas_by_pair[pair_name]
        if len(task_deltas) != len(TASKS):
            continue
        ci_low, ci_high = stratified_bootstrap_ci(
            task_deltas,
            args.seed + 100 + pair_index,
            args.bootstrap_samples,
        )
        flattened = [value for values in task_deltas for value in values]
        overall_results.append(
            {
                "budget": pair_name,
                "tasks": len(task_deltas),
                "n": len(flattened),
                "topic_kv_macro_score": statistics.mean(
                    topic_means_by_pair[pair_name]
                ),
                "snapkv_macro_score": statistics.mean(
                    snapkv_means_by_pair[pair_name]
                ),
                "macro_paired_delta_topic_minus_snapkv": statistics.mean(
                    statistics.mean(values) for values in task_deltas
                ),
                "stratified_delta_ci95_low": ci_low,
                "stratified_delta_ci95_high": ci_high,
                "topic_wins": sum(value > 1e-12 for value in flattened),
                "ties": sum(abs(value) <= 1e-12 for value in flattened),
                "topic_losses": sum(value < -1e-12 for value in flattened),
            }
        )

    result = {
        "passed_alignment_audit": not errors,
        "comparison": "Topic-KV score minus matched-budget SnapKV score",
        "task_results": task_results,
        "overall_results": overall_results,
        "errors": errors,
    }
    output_path = args.snapkv_dir / "comparison.topic_kv_vs_snapkv.json"
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
