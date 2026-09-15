"""Create task-level and stratified cross-task LongBench summaries."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any


def score(row: dict[str, Any]) -> float:
    return float(row.get("longbench_score", row.get("token_f1", 0.0)))


def stratified_bootstrap_ci(
    values_by_task: list[list[float]], seed: int, samples: int
) -> tuple[float, float]:
    if not values_by_task:
        return 0.0, 0.0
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_control(strategy: str, available: set[str]) -> str:
    """Return the paired control for a strategy in old or same-budget matrices."""
    baseline = "full_attention" if "full_attention" in available else "original"
    if strategy in {"original", "full_attention"} or baseline in available:
        return baseline
    if strategy.startswith("hybrid_topic_rr_ranked_m4_b"):
        budget = strategy.rsplit("_b", 1)[-1]
        candidate = f"protected_ranked_m4_b{budget}"
        if candidate in available:
            return candidate
    return strategy


def summarize(exp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    execution = json.loads(
        (exp_dir / "execution_manifest.json").read_text(encoding="utf-8")
    )
    manifest = execution["manifest"]
    strategy_names = [str(row["name"]) for row in manifest["strategies"]]
    task_rows: list[dict[str, Any]] = []
    deltas_by_strategy: dict[str, list[list[float]]] = {
        strategy: [] for strategy in strategy_names
    }
    task_scores_by_strategy: dict[str, list[float]] = {
        strategy: [] for strategy in strategy_names
    }

    for task in manifest["tasks"]:
        task_name = str(task["name"])
        task_dir = exp_dir / task_name
        rows = json.loads((task_dir / "public_summary.json").read_text(encoding="utf-8"))
        aggregate = {
            str(row["strategy"]): row
            for row in json.loads(
                (task_dir / "aggregate.quality_system.json").read_text(encoding="utf-8")
            )
        }
        by_strategy: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_strategy.setdefault(str(row["strategy"]), []).append(row)
        available = set(by_strategy)

        for strategy in strategy_names:
            strategy_rows = by_strategy.get(strategy, [])
            if len(strategy_rows) != int(task["num_samples"]):
                raise ValueError(
                    f"{task_name}/{strategy}: expected {task['num_samples']} rows, "
                    f"found {len(strategy_rows)}"
                )
            scores = [score(row) for row in strategy_rows]
            control_name = comparison_control(strategy, available)
            control_rows = {
                int(row["sample_index"]): score(row)
                for row in by_strategy.get(control_name, [])
            }
            missing = [
                int(row["sample_index"])
                for row in strategy_rows
                if int(row["sample_index"]) not in control_rows
            ]
            if missing:
                raise ValueError(
                    f"{task_name}/{strategy}: missing paired control "
                    f"{control_name} for sample indices {missing}"
                )
            deltas = [
                score(row) - control_rows[int(row["sample_index"])]
                for row in strategy_rows
            ]
            deltas_by_strategy[strategy].append(deltas)
            task_scores_by_strategy[strategy].append(statistics.mean(scores))
            agg = aggregate[strategy]
            task_rows.append(
                {
                    "task": task_name,
                    "strategy": strategy,
                    "comparison_strategy": control_name,
                    "n": len(strategy_rows),
                    "mean_longbench_score": statistics.mean(scores),
                    "mean_paired_delta": statistics.mean(deltas),
                    "mean_paired_delta_vs_original": statistics.mean(deltas),
                    "paired_delta_ci95_low": agg["paired_delta_ci95_low"],
                    "paired_delta_ci95_high": agg["paired_delta_ci95_high"],
                    "wins_vs_original": sum(delta > 1e-12 for delta in deltas),
                    "ties_vs_original": sum(abs(delta) <= 1e-12 for delta in deltas),
                    "losses_vs_original": sum(delta < -1e-12 for delta in deltas),
                    "retrieved_ref_reduction_vs_original": agg.get(
                        "retrieved_ref_reduction_vs_original", 0.0
                    ),
                }
            )

    overall_rows: list[dict[str, Any]] = []
    bootstrap_samples = int(manifest["settings"]["bootstrap_samples"])
    seed = int(manifest["settings"]["seed"])
    for strategy_index, strategy in enumerate(strategy_names):
        task_deltas = deltas_by_strategy[strategy]
        ci_low, ci_high = stratified_bootstrap_ci(
            task_deltas, seed + strategy_index, bootstrap_samples
        )
        flattened = [value for task_values in task_deltas for value in task_values]
        strategy_task_rows = [
            row for row in task_rows if row["strategy"] == strategy
        ]
        overall_rows.append(
            {
                "strategy": strategy,
                "comparison_strategy": strategy_task_rows[0]["comparison_strategy"],
                "tasks": len(task_deltas),
                "n": len(flattened),
                "macro_mean_longbench_score": statistics.mean(
                    task_scores_by_strategy[strategy]
                ),
                "macro_mean_paired_delta_vs_original": statistics.mean(
                    statistics.mean(values) for values in task_deltas
                ),
                "macro_mean_paired_delta": statistics.mean(
                    statistics.mean(values) for values in task_deltas
                ),
                "stratified_paired_delta_ci95_low": ci_low,
                "stratified_paired_delta_ci95_high": ci_high,
                "wins_vs_original": sum(value > 1e-12 for value in flattened),
                "ties_vs_original": sum(abs(value) <= 1e-12 for value in flattened),
                "losses_vs_original": sum(value < -1e-12 for value in flattened),
                "macro_mean_retrieved_ref_reduction_vs_original": statistics.mean(
                    float(row["retrieved_ref_reduction_vs_original"])
                    for row in strategy_task_rows
                ),
            }
        )
    return task_rows, overall_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    args = parser.parse_args()
    task_rows, overall_rows = summarize(args.exp_dir)
    (args.exp_dir / "aggregate.cross_task_tasks.json").write_text(
        json.dumps(task_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.exp_dir / "aggregate.cross_task.json").write_text(
        json.dumps(overall_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(args.exp_dir / "aggregate.cross_task_tasks.csv", task_rows)
    write_csv(args.exp_dir / "aggregate.cross_task.csv", overall_rows)
    print(json.dumps(overall_rows, indent=2))


if __name__ == "__main__":
    main()
