"""Audit completeness, isolation, and deterministic adaptive equivalence."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any


TRACE_FILES = ("generated.txt", "retrieval_trace.jsonl", "topic_trace.jsonl")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    args = parser.parse_args()

    execution = load_json(args.exp_dir / "execution_manifest.json")
    manifest = execution["manifest"]
    strategies = {row["name"]: row for row in manifest["strategies"]}
    fixed_by_budget = {
        int(row["max_retrieved_tokens"]): row["name"]
        for row in manifest["strategies"]
        if row["type"] == "fixed"
        and row["scheduler"] in {"hybrid_topic_rr", "hybrid_topic_rr_ranked"}
    }
    adaptive = next(
        (row for row in manifest["strategies"] if row["type"] == "adaptive"),
        None,
    )

    errors: list[str] = []
    warnings: list[str] = []
    task_reports: list[dict[str, Any]] = []
    dtype_counts: collections.Counter[str] = collections.Counter()

    for task in manifest["tasks"]:
        task_name = str(task["name"])
        task_dir = args.exp_dir / task_name
        rows = load_json(task_dir / "public_summary.json")
        expected_n = int(task["num_samples"])
        by_strategy: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for row in rows:
            by_strategy[str(row["strategy"])].append(row)

        for strategy_name in strategies:
            strategy_rows = by_strategy[strategy_name]
            found = len(strategy_rows)
            if found != expected_n:
                errors.append(
                    f"{task_name}/{strategy_name}: expected {expected_n}, found {found}"
                )
            sample_indices = [int(row["sample_index"]) for row in strategy_rows]
            if set(sample_indices) != set(range(expected_n)):
                errors.append(
                    f"{task_name}/{strategy_name}: sample indices are not 0..{expected_n - 1}"
                )

        reference_name = "original"
        if not by_strategy.get(reference_name):
            reference_name = next(
                (
                    name
                    for name, spec in strategies.items()
                    if spec["type"] == "fixed"
                    and spec["scheduler"] in {"protected_ranked", "protected_recent"}
                ),
                next(iter(strategies)),
            )
        reference_rows = by_strategy.get(reference_name, [])
        reference_by_sample = {
            int(row["sample_index"]): int(row["source_index"]) for row in reference_rows
        }
        source_indices = [int(row["source_index"]) for row in reference_rows]
        duplicate_sources = sorted(
            source for source, count in collections.Counter(source_indices).items() if count > 1
        )
        excluded = set(int(value) for value in task.get("exclude_indices", []))
        exclusion_overlap = sorted(set(source_indices) & excluded)
        if len(set(source_indices)) != expected_n:
            errors.append(f"{task_name}: duplicate sources {duplicate_sources}")
        if exclusion_overlap:
            errors.append(f"{task_name}: excluded sources selected {exclusion_overlap}")
        for strategy_name, strategy_rows in by_strategy.items():
            mismatched_sources = [
                int(row["sample_index"])
                for row in strategy_rows
                if reference_by_sample.get(int(row["sample_index"]))
                != int(row["source_index"])
            ]
            if mismatched_sources:
                errors.append(
                    f"{task_name}/{strategy_name}: source mismatch at samples "
                    f"{mismatched_sources}"
                )

        branch_counts: collections.Counter[str] = collections.Counter()
        adaptive_mismatches: list[dict[str, Any]] = []
        for strategy_name, strategy_rows in by_strategy.items():
            for row in strategy_rows:
                run_dir = task_dir / f"sample{int(row['sample_index']):03d}__{strategy_name}"
                meta_path = run_dir / "run_meta.json"
                if not meta_path.exists():
                    errors.append(f"{task_name}/{run_dir.name}: missing run_meta.json")
                    continue
                meta = load_json(meta_path)
                dtype_counts[str(meta.get("dtype"))] += 1
                if int(meta.get("hnsw_random_seed", -1)) != int(
                    manifest["settings"]["hnsw_random_seed"]
                ):
                    errors.append(f"{task_name}/{run_dir.name}: HNSW seed mismatch")
                if int(meta.get("hnsw_num_threads", -1)) != int(
                    manifest["settings"]["hnsw_num_threads"]
                ):
                    errors.append(f"{task_name}/{run_dir.name}: HNSW thread mismatch")

        if adaptive is not None:
            threshold = int(adaptive["threshold"])
            for row in by_strategy.get(str(adaptive["name"]), []):
                budget = (
                    int(adaptive["short_budget"])
                    if int(row["original_prompt_tokens"]) < threshold
                    else int(adaptive["long_budget"])
                )
                branch_counts[f"b{budget}"] += 1
                if int(row["effective_max_retrieved_tokens"]) != budget:
                    errors.append(
                        f"{task_name}/sample{int(row['sample_index']):03d}: "
                        "adaptive budget mismatch"
                    )
                    continue
                fixed_name = fixed_by_budget.get(budget)
                if fixed_name is None:
                    errors.append(f"{task_name}: no fixed strategy for adaptive b{budget}")
                    continue
                sample_index = int(row["sample_index"])
                adaptive_dir = task_dir / f"sample{sample_index:03d}__{adaptive['name']}"
                fixed_dir = task_dir / f"sample{sample_index:03d}__{fixed_name}"
                different = [
                    name
                    for name in TRACE_FILES
                    if (adaptive_dir / name).read_bytes() != (fixed_dir / name).read_bytes()
                ]
                if different:
                    adaptive_mismatches.append(
                        {"sample_index": sample_index, "fixed": fixed_name, "files": different}
                    )
            if adaptive_mismatches:
                errors.append(
                    f"{task_name}: {len(adaptive_mismatches)} adaptive/fixed trace mismatches"
                )

        task_reports.append(
            {
                "task": task_name,
                "strategy_counts": {
                    name: len(by_strategy.get(name, [])) for name in strategies
                },
                "unique_source_count": len(set(source_indices)),
                "source_indices": source_indices,
                "prompt_truncated_count": sum(
                    bool(row.get("prompt_truncated")) for row in reference_rows
                ),
                "exclusion_overlap": exclusion_overlap,
                "adaptive_branch_counts": dict(sorted(branch_counts.items())),
                "adaptive_fixed_mismatches": adaptive_mismatches,
            }
        )

    declared_dtype = str(manifest.get("dtype"))
    actual_dtypes = sorted(dtype_counts)
    if actual_dtypes != [declared_dtype]:
        warnings.append(
            f"manifest dtype is {declared_dtype}; run metadata contains {actual_dtypes}"
        )

    report = {
        "status": "failed" if errors else ("pass_with_warnings" if warnings else "passed"),
        "errors": errors,
        "warnings": warnings,
        "declared_dtype": declared_dtype,
        "actual_dtype_counts": dict(sorted(dtype_counts.items())),
        "tasks": task_reports,
    }
    output_path = args.exp_dir / "audit.cross_task.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
