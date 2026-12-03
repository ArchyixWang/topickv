"""Audit the NPC 2026 frozen cross-task baseline matrix."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


EXPECTED = {
    "topic_kv": ("topic_shared_guarded_mips_f050", 4, 0.9),
    "full_attention": ("original", 1, 0.0),
    "naive_offload": ("naive_offload", 1, 0.9),
    "magicpig_l8_k90": ("magicpig_l8_k90", 4, 0.9),
    "hnsw_control": ("protected_ranked", 1, 0.9),
}
FILES = ("generated.txt", "public_score.json", "run_meta.json", "summary.json")
OFFLOAD_TRACE_FILES = ("retrieval_trace.jsonl", "topic_trace.jsonl")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def close(errors: list[str], label: str, actual: Any, expected: float) -> None:
    if actual is None or not math.isclose(float(actual), expected, abs_tol=1e-9):
        errors.append(f"{label}: expected {expected}, got {actual}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.exp_dir.resolve()
    execution = load(root / "execution_manifest.json")
    manifest = execution["manifest"]
    errors: list[str] = []
    warnings: list[str] = []
    counts: Counter[str] = Counter()
    all_records: list[dict[str, Any]] = []
    for task in manifest["tasks"]:
        name = str(task["name"])
        task_dir = root / name
        rows = load(task_dir / "public_summary.json")
        by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_strategy[str(row["strategy"])].append(row)
        expected_n = int(task["num_samples"])
        if len(rows) != expected_n * len(EXPECTED):
            errors.append(f"{name}: expected {expected_n * len(EXPECTED)} rows, got {len(rows)}")
        identity_by_sample: dict[str, dict[int, tuple[int, str]]] = {}
        for strategy, (scheduler, multiplier, offload) in EXPECTED.items():
            strategy_rows = by_strategy.get(strategy, [])
            counts[f"{name}/{strategy}"] = len(strategy_rows)
            if len(strategy_rows) != expected_n:
                errors.append(f"{name}/{strategy}: expected {expected_n}, got {len(strategy_rows)}")
            identity_by_sample[strategy] = {
                int(row["sample_index"]): (int(row["source_index"]), str(row.get("sample_id", "")))
                for row in strategy_rows
            }
            if set(identity_by_sample[strategy]) != set(range(expected_n)):
                errors.append(f"{name}/{strategy}: sample indices are not 0..{expected_n - 1}")
            if len({value[0] for value in identity_by_sample[strategy].values()}) != expected_n:
                errors.append(f"{name}/{strategy}: duplicate source indices")
            if identity_by_sample[strategy] != identity_by_sample.get("topic_kv", identity_by_sample[strategy]):
                errors.append(f"{name}/{strategy}: source identity differs from TopicKV")
            declared_sources = [int(value) for value in task["source_indices"]]
            if [identity_by_sample[strategy].get(i, (-1, ""))[0] for i in range(expected_n)] != declared_sources:
                errors.append(f"{name}/{strategy}: source indices differ from frozen manifest")
            for row in strategy_rows:
                sample = int(row["sample_index"])
                run_dir = task_dir / f"sample{sample:03d}__{strategy}"
                label = f"{name}/sample{sample:03d}__{strategy}"
                for filename in FILES:
                    path = run_dir / filename
                    if not path.exists() or path.stat().st_size == 0:
                        errors.append(f"{label}: missing or empty {filename}")
                if strategy != "full_attention":
                    for filename in OFFLOAD_TRACE_FILES:
                        path = run_dir / filename
                        if not path.exists() or path.stat().st_size == 0:
                            errors.append(f"{label}: missing or empty {filename}")
                if not (run_dir / "run_meta.json").exists() or not (run_dir / "summary.json").exists():
                    continue
                meta = load(run_dir / "run_meta.json")
                summary = load(run_dir / "summary.json")
                scheduler_stats = summary.get("candidate_scheduler_perf") or {}
                retriever = summary.get("retriever_perf") or {}
                if row.get("effective_scheduler") != scheduler or meta.get("scheduler") != scheduler:
                    errors.append(f"{label}: scheduler mismatch")
                close(errors, f"{label} offload ratio", meta.get("offload_ratio"), offload)
                if int(meta.get("top_k_per_head", -1)) != 4:
                    errors.append(f"{label}: B mismatch")
                if int(row.get("effective_candidate_multiplier", -1)) != multiplier:
                    errors.append(f"{label}: candidate multiplier mismatch")
                if bool(row.get("prompt_truncated")):
                    errors.append(f"{label}: prompt truncated")
                if strategy != "full_attention":
                    if int(retriever.get("retrieve_calls", 0)) <= 0:
                        errors.append(f"{label}: no retrieval calls")
                    if strategy != "naive_offload" and int(retriever.get("budget_mismatch_query_selections", -1)) != 0:
                        errors.append(f"{label}: budget mismatch")
                    if strategy != "naive_offload":
                        if int(retriever.get("min_selected_tokens_per_query", -1)) != 4:
                            errors.append(f"{label}: minimum selected-token budget mismatch")
                        if int(retriever.get("max_selected_tokens_per_query", -1)) != 4:
                            errors.append(f"{label}: maximum selected-token budget mismatch")
                if strategy == "topic_kv" and int(scheduler_stats.get("route_calls", 0)) <= 0:
                    errors.append(f"{label}: no TopicKV route calls")
                if strategy == "magicpig_l8_k90":
                    if int(scheduler_stats.get("magicpig_num_tables", -1)) != 8:
                        errors.append(f"{label}: MagicPIG table count mismatch")
                    if int(scheduler_stats.get("magicpig_hash_bits", -1)) != 90:
                        errors.append(f"{label}: MagicPIG hash-bit count mismatch")
                if strategy == "full_attention" and int(retriever.get("retrieve_calls", 0)) != 0:
                    errors.append(f"{label}: Full Attention unexpectedly performed CPU retrieval")
                all_records.append({"task": name, "strategy": strategy, "sample_index": sample, "source_index": int(row["source_index"]), "score": float(row.get("longbench_score", 0.0))})
    report = {
        "status": "PASS" if not errors else "FAIL",
        "experiment_id": manifest.get("experiment_id"),
        "counts": dict(sorted(counts.items())),
        "errors": errors,
        "warnings": warnings,
        "records": all_records,
    }
    out = root / "audit.npc2026_e2.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
