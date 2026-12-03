"""Audit the frozen NPC 2026 semantic-routing ablation."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EXPECTED_STRATEGIES = {
    "topic_kv": {
        "scheduler": "topic_shared_guarded_mips_f050",
        "routing_mode": "semantic_centered_bound",
        "semantic_weight": 0.25,
        "semantic_decay": 0.8,
        "semantic_window": 64,
        "semantic_routes": True,
    },
    "key_only": {
        "scheduler": "topic_shared_fixed_radius_a05",
        "routing_mode": "radius_calibrated",
        "semantic_weight": 0.0,
        "semantic_decay": 1.0,
        "semantic_window": 1,
        "semantic_routes": False,
    },
}
REQUIRED_RUN_FILES = (
    "generated.txt",
    "public_score.json",
    "retrieval_trace.jsonl",
    "run_meta.json",
    "summary.json",
    "topic_trace.jsonl",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def equal(failures: list[str], label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        failures.append(f"{label}: expected {expected!r}, got {actual!r}")


def close(
    failures: list[str], label: str, actual: Any, expected: float, tol: float = 1e-9
) -> None:
    if actual is None or not math.isclose(float(actual), expected, abs_tol=tol):
        failures.append(f"{label}: expected {expected!r}, got {actual!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = args.exp_dir.resolve()
    output = args.output or exp_dir / "audit.npc2026_e1a.json"
    failures: list[str] = []
    warnings: list[str] = []

    execution_path = exp_dir / "execution_manifest.json"
    if not execution_path.exists():
        raise SystemExit(f"Missing execution manifest: {execution_path}")
    execution = load_json(execution_path)
    manifest = execution["manifest"]
    settings = manifest["settings"]
    tasks = {str(task["name"]): task for task in manifest["tasks"]}
    declared = {str(row["name"]): row for row in manifest["strategies"]}
    equal(failures, "declared strategies", set(declared), set(EXPECTED_STRATEGIES))

    execution_rows = {str(row["task"]): row for row in execution.get("tasks", [])}
    equal(failures, "executed tasks", set(execution_rows), set(tasks))
    if not execution.get("finished_at"):
        failures.append("execution manifest has no finished_at timestamp")
    for task_name, row in execution_rows.items():
        equal(failures, f"{task_name} execution status", row.get("status"), "completed")
        equal(failures, f"{task_name} return code", row.get("returncode"), 0)

    artifact_failures = sorted(exp_dir.rglob("failure.json"))
    failures.extend(f"failure artifact: {path}" for path in artifact_failures)
    counts: Counter[tuple[str, str]] = Counter()
    sources: dict[tuple[str, str], dict[int, tuple[int, str]]] = defaultdict(dict)
    records: list[dict[str, Any]] = []

    for task_name, task in tasks.items():
        task_dir = exp_dir / task_name
        summary_path = task_dir / "public_summary.json"
        status_path = task_dir / "run_status.json"
        if not summary_path.exists() or not status_path.exists():
            failures.append(f"{task_name}: missing public_summary.json or run_status.json")
            continue
        task_summary = load_json(summary_path)
        run_status = load_json(status_path)
        expected_n = int(task["num_samples"])
        equal(failures, f"{task_name} selected samples", run_status.get("selected_samples"), expected_n)
        equal(
            failures,
            f"{task_name} result count",
            run_status.get("num_results"),
            expected_n * len(EXPECTED_STRATEGIES),
        )
        equal(failures, f"{task_name} summary rows", len(task_summary), expected_n * 2)

        for score in task_summary:
            strategy = str(score.get("strategy"))
            sample_index = int(score.get("sample_index", -1))
            run_dir = task_dir / f"sample{sample_index:03d}__{strategy}"
            label = f"{task_name}/sample{sample_index:03d}__{strategy}"
            counts[(task_name, strategy)] += 1
            if strategy not in EXPECTED_STRATEGIES:
                failures.append(f"{label}: unexpected strategy")
                continue
            for filename in REQUIRED_RUN_FILES:
                path = run_dir / filename
                if not path.exists() or path.stat().st_size == 0:
                    failures.append(f"{label}: missing or empty {filename}")
            if not (run_dir / "run_meta.json").exists() or not (run_dir / "summary.json").exists():
                continue

            meta = load_json(run_dir / "run_meta.json")
            system = load_json(run_dir / "summary.json")
            scheduler = system.get("candidate_scheduler_perf") or {}
            retriever = system.get("retriever_perf") or {}
            spec = EXPECTED_STRATEGIES[strategy]
            source_index = int(score.get("source_index", -1))
            sample_id = str(score.get("sample_id", ""))
            sources[(task_name, strategy)][sample_index] = (source_index, sample_id)

            equal(failures, f"{label} scheduler", score.get("effective_scheduler"), spec["scheduler"])
            equal(failures, f"{label} metadata scheduler", meta.get("scheduler"), spec["scheduler"])
            equal(failures, f"{label} dtype", meta.get("dtype"), manifest["dtype"])
            close(failures, f"{label} offload ratio", meta.get("offload_ratio"), 0.9)
            equal(failures, f"{label} B", meta.get("top_k_per_head"), 4)
            equal(failures, f"{label} candidate multiplier", score.get("effective_candidate_multiplier"), 4)
            equal(failures, f"{label} metadata candidate multiplier", meta.get("candidate_multiplier"), 4)
            equal(failures, f"{label} global cap", score.get("effective_max_retrieved_tokens"), 0)
            equal(failures, f"{label} metadata global cap", meta.get("max_retrieved_tokens"), 0)
            close(failures, f"{label} scan fraction", meta.get("topic_scan_fraction"), 0.25)
            close(failures, f"{label} fallback CLI", meta.get("topic_fallback_fraction"), 0.5)
            equal(failures, f"{label} HNSW seed", meta.get("hnsw_random_seed"), 100)
            equal(failures, f"{label} HNSW threads", meta.get("hnsw_num_threads"), 1)
            equal(failures, f"{label} prompt truncated", bool(score.get("prompt_truncated")), False)
            if int(score.get("original_prompt_tokens", 0)) > int(settings["max_prompt_tokens"]):
                failures.append(f"{label}: original prompt exceeds frozen prompt limit")
            if source_index in {int(value) for value in task.get("exclude_indices", [])}:
                failures.append(f"{label}: excluded source index {source_index}")

            equal(failures, f"{label} topology", scheduler.get("topology_mode"), "fixed")
            equal(failures, f"{label} routing", scheduler.get("routing_mode"), spec["routing_mode"])
            close(failures, f"{label} semantic weight", scheduler.get("semantic_fusion_weight"), spec["semantic_weight"])
            close(failures, f"{label} semantic decay", scheduler.get("semantic_query_decay"), spec["semantic_decay"])
            equal(failures, f"{label} semantic window", scheduler.get("semantic_query_window"), spec["semantic_window"])
            close(failures, f"{label} radius penalty", scheduler.get("radius_penalty"), 0.5)
            close(failures, f"{label} effective fallback", scheduler.get("fallback_fraction"), 0.5)
            close(failures, f"{label} topic candidate fraction", scheduler.get("topic_candidate_fraction"), 0.5)

            candidate_budget = 16
            route_calls = int(scheduler.get("route_calls", 0))
            equal(failures, f"{label} minimum candidates", scheduler.get("min_candidates"), candidate_budget)
            equal(failures, f"{label} maximum candidates", scheduler.get("max_candidates"), candidate_budget)
            equal(failures, f"{label} candidate references", scheduler.get("candidate_refs"), route_calls * candidate_budget)
            equal(failures, f"{label} fallback references", scheduler.get("fallback_candidate_refs"), route_calls * 8)
            semantic_calls = int(scheduler.get("semantic_fusion_route_calls", 0))
            expected_semantic_calls = route_calls if spec["semantic_routes"] else 0
            equal(failures, f"{label} semantic route calls", semantic_calls, expected_semantic_calls)
            if route_calls <= 0:
                failures.append(f"{label}: no scheduler route calls")
            if int(scheduler.get("semantic_tree_builds", 0)) != 1:
                failures.append(f"{label}: expected one shared tree build")
            if int(scheduler.get("layer_region_stat_builds", 0)) <= 0:
                failures.append(f"{label}: no layer-region statistics")
            equal(failures, f"{label} minimum selected", retriever.get("min_selected_tokens_per_query"), 4)
            equal(failures, f"{label} maximum selected", retriever.get("max_selected_tokens_per_query"), 4)
            equal(failures, f"{label} budget mismatches", retriever.get("budget_mismatch_query_selections"), 0)

            records.append(
                {
                    "task": task_name,
                    "strategy": strategy,
                    "sample_index": sample_index,
                    "source_index": source_index,
                    "sample_id": sample_id,
                    "longbench_score": float(score.get("longbench_score", 0.0)),
                    "route_calls": route_calls,
                    "candidate_refs": int(scheduler.get("candidate_refs", 0)),
                    "fallback_candidate_refs": int(scheduler.get("fallback_candidate_refs", 0)),
                    "retrieved_token_refs": int(retriever.get("retrieved_token_refs", 0)),
                }
            )

        for strategy in EXPECTED_STRATEGIES:
            equal(failures, f"{task_name}/{strategy} count", counts[(task_name, strategy)], expected_n)
            sample_indices = set(sources[(task_name, strategy)])
            equal(failures, f"{task_name}/{strategy} sample indices", sample_indices, set(range(expected_n)))
            source_values = [value[0] for value in sources[(task_name, strategy)].values()]
            if len(set(source_values)) != expected_n:
                failures.append(f"{task_name}/{strategy}: duplicate source indices")
        equal(
            failures,
            f"{task_name} paired source identities",
            sources[(task_name, "topic_kv")],
            sources[(task_name, "key_only")],
        )

    if any(path.stat().st_size == 0 for path in exp_dir.rglob("process.log")):
        warnings.append("one or more task process logs are empty")
    report = {
        "status": "PASS" if not failures else "FAIL",
        "experiment_id": manifest.get("experiment_id"),
        "tasks": list(tasks),
        "strategies": list(EXPECTED_STRATEGIES),
        "score_files": len(records),
        "failure_artifacts": len(artifact_failures),
        "counts": {f"{task}/{strategy}": count for (task, strategy), count in sorted(counts.items())},
        "failures": failures,
        "warnings": warnings,
        "records": records,
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
