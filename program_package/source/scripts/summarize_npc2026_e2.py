"""Create publication-facing summaries for the NPC 2026 E2 matrix."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


FULL = "full_attention"
TOPIC = "topic_kv"
METHODS = (TOPIC, FULL, "naive_offload", "magicpig_l8_k90", "hnsw_control")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(row: dict[str, Any]) -> float:
    return float(row.get("longbench_score", row.get("token_f1", 0.0)))


def percentile_ci(values: list[float], seed: int, samples: int) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    draws = [statistics.mean(values[rng.randrange(len(values))] for _ in values) for _ in range(samples)]
    draws.sort()
    return draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]


def stratified_ci(values: dict[str, list[float]], seed: int, samples: int) -> tuple[float, float]:
    rng = random.Random(seed)
    task_names = sorted(values)
    draws = []
    for _ in range(samples):
        task_means = []
        for task in task_names:
            task_values = values[task]
            task_means.append(statistics.mean(task_values[rng.randrange(len(task_values))] for _ in task_values))
        draws.append(statistics.mean(task_means))
    draws.sort()
    return draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]


def summarize(exp_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = load(exp_dir / "execution_manifest.json")["manifest"]
    samples = int(manifest["settings"]["bootstrap_samples"])
    seed = int(manifest["settings"]["seed"])
    task_rows: list[dict[str, Any]] = []
    paired_by_method: dict[str, dict[str, list[float]]] = {method: {} for method in METHODS}
    task_scores: dict[str, list[float]] = defaultdict(list)
    method_task_refs: dict[str, list[float]] = defaultdict(list)
    method_task_retrieve: dict[str, list[float]] = defaultdict(list)
    method_task_decode: dict[str, list[float]] = defaultdict(list)
    records_by_task: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}

    for task_index, task in enumerate(manifest["tasks"]):
        task_name = str(task["name"])
        task_dir = exp_dir / task_name
        rows = load(task_dir / "public_summary.json")
        by_method: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        for row in rows:
            by_method[str(row["strategy"])][int(row["sample_index"])] = row
        records_by_task[task_name] = by_method
        if set(by_method) != set(METHODS):
            raise ValueError(f"{task_name}: expected {set(METHODS)}, got {set(by_method)}")
        full_scores = {idx: score(row) for idx, row in by_method[FULL].items()}
        for method_index, method in enumerate(METHODS):
            method_rows = by_method[method]
            values = [score(method_rows[idx]) for idx in sorted(method_rows)]
            deltas = [score(method_rows[idx]) - full_scores[idx] for idx in sorted(method_rows)]
            refs, retrieve_seconds, decode_seconds = [], [], []
            for idx in sorted(method_rows):
                summary = load(task_dir / f"sample{idx:03d}__{method}" / "summary.json")
                perf = summary.get("retriever_perf") or {}
                refs.append(float(perf.get("retrieved_token_refs", 0.0)))
                retrieve_seconds.append(float(perf.get("total_retrieve_seconds", 0.0)))
                decode_seconds.append(float(summary.get("decode_seconds", 0.0)))
            ci_low, ci_high = percentile_ci(deltas, seed + 100 * task_index + method_index, samples)
            mean_refs = statistics.mean(refs)
            mean_retrieve = statistics.mean(retrieve_seconds)
            mean_decode = statistics.mean(decode_seconds)
            task_rows.append({
                "task": task_name,
                "method": method,
                "n": len(values),
                "mean_longbench_score": statistics.mean(values),
                "mean_paired_delta_vs_full": statistics.mean(deltas),
                "paired_delta_ci95_low": ci_low,
                "paired_delta_ci95_high": ci_high,
                "wins_vs_full": sum(value > 1e-12 for value in deltas),
                "ties_vs_full": sum(abs(value) <= 1e-12 for value in deltas),
                "losses_vs_full": sum(value < -1e-12 for value in deltas),
                "mean_post_gqa_retrieved_rows": mean_refs,
                "mean_retrieval_seconds": mean_retrieve,
                "mean_decode_seconds": mean_decode,
            })
            paired_by_method[method][task_name] = deltas
            task_scores[method].append(statistics.mean(values))
            method_task_refs[method].append(mean_refs)
            method_task_retrieve[method].append(mean_retrieve)
            method_task_decode[method].append(mean_decode)

    overall_rows: list[dict[str, Any]] = []
    for method_index, method in enumerate(METHODS):
        deltas = paired_by_method[method]
        ci_low, ci_high = stratified_ci(deltas, seed + 1000 + method_index, samples)
        flat = [value for task_values in deltas.values() for value in task_values]
        overall_rows.append({
            "method": method,
            "tasks": len(deltas),
            "n": len(flat),
            "macro_mean_longbench_score": statistics.mean(task_scores[method]),
            "macro_mean_paired_delta_vs_full": statistics.mean(statistics.mean(values) for values in deltas.values()),
            "stratified_delta_ci95_low": ci_low,
            "stratified_delta_ci95_high": ci_high,
            "wins_vs_full": sum(value > 1e-12 for value in flat),
            "ties_vs_full": sum(abs(value) <= 1e-12 for value in flat),
            "losses_vs_full": sum(value < -1e-12 for value in flat),
            "macro_mean_post_gqa_retrieved_rows": statistics.mean(method_task_refs[method]),
            "macro_mean_retrieval_seconds": statistics.mean(method_task_retrieve[method]),
            "macro_mean_decode_seconds": statistics.mean(method_task_decode[method]),
        })

    comparisons: list[dict[str, Any]] = []
    for control_index, control in enumerate(method for method in METHODS if method != TOPIC):
        by_task: dict[str, list[float]] = {}
        for task_name, by_method in records_by_task.items():
            indices = sorted(by_method[TOPIC])
            by_task[task_name] = [score(by_method[TOPIC][idx]) - score(by_method[control][idx]) for idx in indices]
        ci_low, ci_high = stratified_ci(by_task, seed + 2000 + control_index, samples)
        flat = [value for values in by_task.values() for value in values]
        comparisons.append({
            "method": TOPIC,
            "control": control,
            "n": len(flat),
            "macro_mean_paired_delta": statistics.mean(statistics.mean(values) for values in by_task.values()),
            "stratified_delta_ci95_low": ci_low,
            "stratified_delta_ci95_high": ci_high,
            "wins": sum(value > 1e-12 for value in flat),
            "ties": sum(abs(value) <= 1e-12 for value in flat),
            "losses": sum(value < -1e-12 for value in flat),
        })
    return task_rows, overall_rows, comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    args = parser.parse_args()
    task_rows, overall_rows, comparisons = summarize(args.exp_dir.resolve())
    outputs = {
        "npc2026_e2_task_results": task_rows,
        "npc2026_e2_overall": overall_rows,
        "npc2026_e2_pairwise": comparisons,
    }
    for stem, rows in outputs.items():
        (args.exp_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_csv(args.exp_dir / f"{stem}.csv", rows)
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
