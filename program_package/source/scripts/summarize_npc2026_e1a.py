"""Summarize TopicKV minus Key-only with paired, task-stratified inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any


TOPIC = "topic_kv"
CONTROL = "key_only"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(sorted_values: list[float], probability: float) -> float:
    index = probability * (len(sorted_values) - 1)
    lower = int(index)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = index - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def bootstrap_mean_ci(values: list[float], *, samples: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    draws = [statistics.fmean(rng.choice(values) for _ in values) for _ in range(samples)]
    draws.sort()
    return percentile(draws, 0.025), percentile(draws, 0.975)


def stratified_macro_ci(
    values_by_task: list[list[float]], *, samples: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(samples):
        task_means = [
            statistics.fmean(rng.choice(values) for _ in values)
            for values in values_by_task
        ]
        draws.append(statistics.fmean(task_means))
    draws.sort()
    return percentile(draws, 0.025), percentile(draws, 0.975)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def perf_for(run_dir: Path) -> dict[str, float]:
    summary = load_json(run_dir / "summary.json")
    retriever = summary.get("retriever_perf") or {}
    scheduler = summary.get("candidate_scheduler_perf") or {}
    return {
        "retrieved_refs": float(retriever.get("retrieved_token_refs", 0)),
        "selected_refs": float(retriever.get("selected_per_query_refs", 0)),
        "candidate_refs": float(scheduler.get("candidate_refs", 0)),
        "retrieval_seconds": float(retriever.get("total_retrieve_seconds", 0.0)),
        "decode_seconds": float(summary.get("decode_seconds", 0.0)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = args.exp_dir.resolve()
    execution_path = exp_dir / "execution_manifest.json"
    execution = load_json(execution_path)
    manifest = execution["manifest"]
    audit_path = exp_dir / "audit.npc2026_e1a.json"
    if not audit_path.exists() or load_json(audit_path).get("status") != "PASS":
        raise SystemExit("A passing NPC 2026 E1a audit is required before summarization")

    seed = int(manifest["settings"]["seed"])
    samples = int(manifest["settings"]["bootstrap_samples"])
    task_rows: list[dict[str, Any]] = []
    deltas_by_task: list[list[float]] = []
    all_deltas: list[float] = []

    for task_index, task in enumerate(manifest["tasks"]):
        task_name = str(task["name"])
        task_dir = exp_dir / task_name
        public_rows = load_json(task_dir / "public_summary.json")
        by_strategy: dict[str, dict[int, dict[str, Any]]] = {TOPIC: {}, CONTROL: {}}
        for row in public_rows:
            by_strategy[str(row["strategy"])][int(row["sample_index"])] = row
        sample_indices = sorted(by_strategy[TOPIC])
        deltas: list[float] = []
        topic_scores: list[float] = []
        control_scores: list[float] = []
        topic_perf: list[dict[str, float]] = []
        control_perf: list[dict[str, float]] = []
        source_indices: list[int] = []
        for sample_index in sample_indices:
            topic_row = by_strategy[TOPIC][sample_index]
            control_row = by_strategy[CONTROL][sample_index]
            topic_score = float(topic_row["longbench_score"])
            control_score = float(control_row["longbench_score"])
            topic_scores.append(topic_score)
            control_scores.append(control_score)
            deltas.append(topic_score - control_score)
            source_indices.append(int(topic_row["source_index"]))
            topic_perf.append(perf_for(task_dir / f"sample{sample_index:03d}__{TOPIC}"))
            control_perf.append(perf_for(task_dir / f"sample{sample_index:03d}__{CONTROL}"))
        low, high = bootstrap_mean_ci(deltas, samples=samples, seed=seed + task_index)
        deltas_by_task.append(deltas)
        all_deltas.extend(deltas)
        task_rows.append(
            {
                "task": task_name,
                "n": len(deltas),
                "topic_kv_mean_score": statistics.fmean(topic_scores),
                "key_only_mean_score": statistics.fmean(control_scores),
                "mean_paired_delta": statistics.fmean(deltas),
                "paired_delta_ci95_low": low,
                "paired_delta_ci95_high": high,
                "wins": sum(value > 1e-12 for value in deltas),
                "ties": sum(abs(value) <= 1e-12 for value in deltas),
                "losses": sum(value < -1e-12 for value in deltas),
                "topic_kv_mean_retrieved_refs": statistics.fmean(row["retrieved_refs"] for row in topic_perf),
                "key_only_mean_retrieved_refs": statistics.fmean(row["retrieved_refs"] for row in control_perf),
                "topic_kv_mean_candidate_refs": statistics.fmean(row["candidate_refs"] for row in topic_perf),
                "key_only_mean_candidate_refs": statistics.fmean(row["candidate_refs"] for row in control_perf),
                "topic_kv_mean_retrieval_seconds": statistics.fmean(row["retrieval_seconds"] for row in topic_perf),
                "key_only_mean_retrieval_seconds": statistics.fmean(row["retrieval_seconds"] for row in control_perf),
                "topic_kv_mean_decode_seconds": statistics.fmean(row["decode_seconds"] for row in topic_perf),
                "key_only_mean_decode_seconds": statistics.fmean(row["decode_seconds"] for row in control_perf),
                "source_indices": ";".join(str(value) for value in source_indices),
            }
        )

    macro_low, macro_high = stratified_macro_ci(
        deltas_by_task, samples=samples, seed=seed
    )
    overall = {
        "experiment_id": manifest["experiment_id"],
        "comparison": "topic_kv_minus_key_only",
        "tasks": len(task_rows),
        "n": len(all_deltas),
        "macro_mean_topic_kv_score": statistics.fmean(row["topic_kv_mean_score"] for row in task_rows),
        "macro_mean_key_only_score": statistics.fmean(row["key_only_mean_score"] for row in task_rows),
        "macro_mean_paired_delta": statistics.fmean(row["mean_paired_delta"] for row in task_rows),
        "stratified_paired_delta_ci95_low": macro_low,
        "stratified_paired_delta_ci95_high": macro_high,
        "wins": sum(value > 1e-12 for value in all_deltas),
        "ties": sum(abs(value) <= 1e-12 for value in all_deltas),
        "losses": sum(value < -1e-12 for value in all_deltas),
        "bootstrap_samples": samples,
        "seed": seed,
        "execution_manifest_sha256": hashlib.sha256(execution_path.read_bytes()).hexdigest(),
    }

    write_csv(exp_dir / "npc2026_e1a_task_results.csv", task_rows)
    write_csv(exp_dir / "npc2026_e1a_overall.csv", [overall])
    (exp_dir / "npc2026_e1a_task_results.json").write_text(
        json.dumps(task_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (exp_dir / "npc2026_e1a_overall.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# NPC 2026 E1a Semantic-Routing Ablation",
        "",
        "Audit status: **PASS**",
        "",
        "All deltas are paired `TopicKV - Key-only` LongBench scores. The overall confidence interval uses task-stratified bootstrap resampling with equal task weight.",
        "",
        "| Task | n | TopicKV | Key-only | Paired delta | 95% CI | W/T/L |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in task_rows:
        lines.append(
            f"| {row['task']} | {row['n']} | {row['topic_kv_mean_score']:.6f} | "
            f"{row['key_only_mean_score']:.6f} | {row['mean_paired_delta']:+.6f} | "
            f"[{row['paired_delta_ci95_low']:+.6f}, {row['paired_delta_ci95_high']:+.6f}] | "
            f"{row['wins']}/{row['ties']}/{row['losses']} |"
        )
    lines.extend(
        [
            "",
            "| Macro mean | n | TopicKV | Key-only | Paired delta | Stratified 95% CI | W/T/L |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| {overall['tasks']}-task macro | {overall['n']} | {overall['macro_mean_topic_kv_score']:.6f} | "
            f"{overall['macro_mean_key_only_score']:.6f} | {overall['macro_mean_paired_delta']:+.6f} | "
            f"[{overall['stratified_paired_delta_ci95_low']:+.6f}, "
            f"{overall['stratified_paired_delta_ci95_high']:+.6f}] | "
            f"{overall['wins']}/{overall['ties']}/{overall['losses']} |",
        ]
    )
    (exp_dir / "NPC2026_E1A_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
