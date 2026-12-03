"""Recompute task-macro F1 and post-GQA row counts from the compact run table."""
from __future__ import annotations
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

TASKS = {"qasper", "2wikimqa", "hotpotqa", "multifieldqa_en"}
STRATEGIES = {"full_attention", "naive_offload", "hnsw_control", "magicpig_l8_k90", "topic_kv", "flat_page"}
MODELS = ("qwen", "llama", "mistral")


def summarize(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1440:
        raise ValueError(f"Expected 1,440 runs, found {len(rows)}")
    groups = defaultdict(list)
    identities = set()
    prompt_sets = defaultdict(set)
    truncation = defaultdict(set)
    for row in rows:
        identity = (row["model"], row["task"], row["source_index"], row["strategy"])
        if identity in identities:
            raise ValueError(f"Duplicate run: {identity}")
        identities.add(identity)
        truncation[(row["model"], row["task"], row["source_index"])].add(row["prompt_truncated"].lower())
        steps = int(row["decode_steps"])
        if steps <= 0 or steps != int(row["generated_tokens"]) - 1:
            raise ValueError(f"Invalid decode-step count: {identity}")
        measured = float(row["cpu_kv_rows"]) / steps
        if not math.isclose(measured, float(row["cpu_kv_rows_per_decode_token"]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Row normalization mismatch: {identity}")
        groups[(row["model"], row["strategy"], row["task"])].append((float(row["score"]), measured))
        prompt_sets[(row["model"], row["strategy"], row["task"])].add(row["source_index"])
    if any(len(flags) != 1 or not flags <= {"true", "false"} for flags in truncation.values()):
        raise ValueError("Truncation must be consistent across strategies for each model/prompt")
    expected = {(model, strategy, task) for model in MODELS for strategy in STRATEGIES for task in TASKS}
    if set(groups) != expected or any(len(group) != 20 for group in groups.values()):
        raise ValueError("Expected three models, six strategies, four tasks and 20 prompts per cell")
    for task in TASKS:
        shared = [prompt_sets[(model, strategy, task)] for model in MODELS for strategy in STRATEGIES]
        if any(sample != shared[0] for sample in shared):
            raise ValueError(f"Prompt identity mismatch: {task}")
    result = []
    for model in MODELS:
        baseline = statistics.mean(statistics.mean(v[1] for v in groups[(model, "hnsw_control", task)]) for task in TASKS)
        for strategy in sorted(STRATEGIES):
            f1 = statistics.mean(statistics.mean(v[0] for v in groups[(model, strategy, task)]) for task in TASKS)
            selected = statistics.mean(statistics.mean(v[1] for v in groups[(model, strategy, task)]) for task in TASKS)
            result.append({"model": model, "strategy": strategy, "macro_f1_0_100": 100 * f1,
                           "post_gqa_rows_per_decode_token": selected,
                           "row_reduction_vs_hnsw_percent": None if strategy == "full_attention" else 100 * (1 - selected / baseline)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[3] / "data_package/ispa2026/per_run.csv")
    args = parser.parse_args()
    results = summarize(args.input)
    print("Validated 1,440 runs: 3 models x 6 strategies x 4 tasks x 20 shared prompts.")
    print("model      strategy              macro F1   rows/token   reduction vs HNSW")
    for row in results:
        reduction = row["row_reduction_vs_hnsw_percent"]
        reduction_text = "n/a" if reduction is None else f"{reduction:.2f}%"
        print(f"{row['model']:10} {row['strategy']:21} {row['macro_f1_0_100']:8.2f} {row['post_gqa_rows_per_decode_token']:12.2f} {reduction_text:>13}")


if __name__ == "__main__":
    main()
