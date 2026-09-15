"""Audit and summarize the preregistered TopicKV B sweep."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


BUDGETS = (1, 2, 4, 8, 16, 32)
BENCHMARK_SIZES = {"qasper": 4, "mmlu": 8, "gsm8k": 4}
METHOD_SCHEDULERS = {
    "magicpig_l8_k90": "magicpig_l8_k90",
    "topic_guarded_f050": "topic_shared_guarded_mips_f050",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_ci(values: list[float], seed: int = 20260730) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(10000):
        means.append(statistics.fmean(rng.choice(values) for _ in values))
    means.sort()
    return means[249], means[9749]


def collect_run(score_path: Path, benchmark: str, budget: int | None) -> dict[str, Any]:
    score = load(score_path)
    run_dir = score_path.parent
    meta = load(run_dir / "run_meta.json")
    summary = load(run_dir / "summary.json")
    retriever = summary.get("retriever_perf") or {}
    scheduler = summary.get("candidate_scheduler_perf") or {}
    return {
        "benchmark": benchmark,
        "budget": budget,
        "method": score["strategy"],
        "sample_index": int(score["sample_index"]),
        "sample_id": str(score["sample_id"]),
        "source_index": score.get("source_index"),
        "score": float(score["longbench_score"]),
        "metric": score["longbench_metric"],
        "generated": score.get("generated", ""),
        "prompt_truncated": bool(score.get("prompt_truncated")),
        "top_k_per_head": int(meta["top_k_per_head"]),
        "candidate_multiplier": int(meta["candidate_multiplier"]),
        "max_retrieved_tokens": int(meta["max_retrieved_tokens"]),
        "offload_ratio": float(meta["offload_ratio"]),
        "scheduler": meta["scheduler"],
        "retrieved_refs": int(retriever.get("retrieved_token_refs", 0)),
        "selected_refs": int(retriever.get("selected_per_query_refs", 0)),
        "candidate_refs": int(scheduler.get("candidate_refs", 0)),
        "budget_mismatches": int(retriever.get("budget_mismatch_query_selections", 0)),
        "min_selected": retriever.get("min_selected_tokens_per_query"),
        "max_selected": retriever.get("max_selected_tokens_per_query"),
        "min_candidates": scheduler.get("min_candidates"),
        "max_candidates": scheduler.get("max_candidates"),
        "retrieval_seconds": float(retriever.get("total_retrieve_seconds", 0.0)),
        "decode_seconds": float(summary.get("decode_seconds", 0.0)),
        "peak_gpu_bytes": int(summary.get("gpu_peak_memory_allocated_bytes", 0)),
    }


def audit(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for failure in args.exp_dir.rglob("failure.json"):
        failures.append(f"failure artifact: {failure}")

    for benchmark, expected_n in BENCHMARK_SIZES.items():
        full_dir = args.exp_dir / benchmark / "full_attention"
        full_scores = sorted(full_dir.glob("sample*__full_attention/public_score.json"))
        if len(full_scores) != expected_n:
            failures.append(f"{benchmark} full attention count {len(full_scores)} != {expected_n}")
        for path in full_scores:
            record = collect_run(path, benchmark, None)
            records.append(record)
            if record["offload_ratio"] != 0.0 or record["scheduler"] != "original":
                failures.append(f"invalid full attention config: {path}")
            if record["prompt_truncated"]:
                failures.append(f"truncated full attention prompt: {path}")

        expected_ids = {record["sample_index"]: record["sample_id"] for record in records if record["benchmark"] == benchmark and record["method"] == "full_attention"}
        naive_dir = args.exp_dir / benchmark / "naive_offload"
        naive_scores = sorted(naive_dir.glob("sample*__naive_offload/public_score.json"))
        if len(naive_scores) != expected_n:
            failures.append(f"{benchmark} naive offload count {len(naive_scores)} != {expected_n}")
        for path in naive_scores:
            record = collect_run(path, benchmark, None)
            records.append(record)
            label = f"{benchmark} naive sample={record['sample_index']}"
            if record["sample_id"] != expected_ids.get(record["sample_index"]):
                failures.append(f"{label}: source identity mismatch")
            if record["prompt_truncated"]:
                failures.append(f"{label}: prompt truncated")
            if record["offload_ratio"] != 0.9 or record["scheduler"] != "naive_offload":
                failures.append(f"{label}: invalid naive configuration")
            if record["max_retrieved_tokens"] != 0:
                failures.append(f"{label}: global cap {record['max_retrieved_tokens']} != 0")

        for budget in BUDGETS:
            budget_dir = args.exp_dir / benchmark / f"b{budget}"
            for method, expected_scheduler in METHOD_SCHEDULERS.items():
                paths = sorted(budget_dir.glob(f"sample*__{method}/public_score.json"))
                if len(paths) != expected_n:
                    failures.append(f"{benchmark} B={budget} {method} count {len(paths)} != {expected_n}")
                for path in paths:
                    record = collect_run(path, benchmark, budget)
                    records.append(record)
                    label = f"{benchmark} B={budget} {method} sample={record['sample_index']}"
                    if record["sample_id"] != expected_ids.get(record["sample_index"]):
                        failures.append(f"{label}: source identity mismatch")
                    if record["prompt_truncated"]:
                        failures.append(f"{label}: prompt truncated")
                    if record["offload_ratio"] != 0.9:
                        failures.append(f"{label}: offload ratio {record['offload_ratio']} != 0.9")
                    if record["top_k_per_head"] != budget:
                        failures.append(f"{label}: top_k {record['top_k_per_head']} != {budget}")
                    if record["candidate_multiplier"] != 4:
                        failures.append(f"{label}: candidate multiplier {record['candidate_multiplier']} != 4")
                    if record["max_retrieved_tokens"] != 0:
                        failures.append(f"{label}: global cap {record['max_retrieved_tokens']} != 0")
                    if record["scheduler"] != expected_scheduler:
                        failures.append(f"{label}: scheduler {record['scheduler']} != {expected_scheduler}")
                    if record["budget_mismatches"] != 0:
                        failures.append(f"{label}: {record['budget_mismatches']} budget mismatches")
                    if record["min_selected"] != budget or record["max_selected"] != budget:
                        failures.append(f"{label}: selected range {record['min_selected']}..{record['max_selected']}")
                    if method == "topic_guarded_f050":
                        expected_candidates = 4 * budget
                        if (
                            record["min_candidates"] is None
                            or record["max_candidates"] is None
                            or record["min_candidates"] < budget
                            or record["max_candidates"] > expected_candidates
                            or record["max_candidates"] != expected_candidates
                        ):
                            failures.append(
                                f"{label}: candidate range {record['min_candidates']}..{record['max_candidates']} "
                                f"outside [{budget}, {expected_candidates}] or never reaches {expected_candidates}"
                            )
    return records, failures


def aggregate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int | None, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record["benchmark"], record["budget"], record["method"])].append(record)
    rows = []
    for (benchmark, budget, method), items in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or 0, item[0][2])):
        rows.append(
            {
                "benchmark": benchmark,
                "budget": "anchor" if budget is None else budget,
                "method": method,
                "n": len(items),
                "mean_score": statistics.fmean(item["score"] for item in items),
                "score_percent": 100.0 * statistics.fmean(item["score"] for item in items),
                "retrieved_refs": sum(item["retrieved_refs"] for item in items),
                "selected_refs": sum(item["selected_refs"] for item in items),
                "gqa_union_rows": sum(item["retrieved_refs"] for item in items),
                "candidate_refs": sum(item["candidate_refs"] for item in items),
                "mean_retrieval_seconds": statistics.fmean(item["retrieval_seconds"] for item in items),
                "mean_decode_seconds": statistics.fmean(item["decode_seconds"] for item in items),
                "mean_peak_gpu_bytes": statistics.fmean(item["peak_gpu_bytes"] for item in items),
            }
        )
    return rows


def paired(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(r["benchmark"], r["budget"], r["method"], r["sample_index"]): r for r in records}
    rows = []
    for benchmark in BENCHMARK_SIZES:
        full = {r["sample_index"]: r for r in records if r["benchmark"] == benchmark and r["method"] == "full_attention"}
        naive = {r["sample_index"]: r for r in records if r["benchmark"] == benchmark and r["method"] == "naive_offload"}
        naive_values = [naive[index]["score"] - anchor["score"] for index, anchor in full.items() if index in naive]
        low, high = bootstrap_ci(naive_values)
        rows.append(
            {
                "benchmark": benchmark,
                "budget": "anchor",
                "method": "naive_offload",
                "n": len(naive_values),
                "mean_delta_vs_full": statistics.fmean(naive_values) if naive_values else float("nan"),
                "ci95_low": low,
                "ci95_high": high,
                "wins": sum(value > 0 for value in naive_values),
                "ties": sum(value == 0 for value in naive_values),
                "losses": sum(value < 0 for value in naive_values),
                "output_change_rate": statistics.fmean(
                    float(naive[index]["generated"].strip() != anchor["generated"].strip())
                    for index, anchor in full.items() if index in naive
                ) if naive_values else float("nan"),
            }
        )
        for budget in BUDGETS:
            for method in METHOD_SCHEDULERS:
                values = []
                changed = 0
                wins = ties = losses = 0
                for sample_index, anchor in full.items():
                    item = lookup.get((benchmark, budget, method, sample_index))
                    if item is None:
                        continue
                    delta = item["score"] - anchor["score"]
                    values.append(delta)
                    changed += item["generated"].strip() != anchor["generated"].strip()
                    wins += delta > 0
                    ties += delta == 0
                    losses += delta < 0
                low, high = bootstrap_ci(values)
                rows.append(
                    {
                        "benchmark": benchmark,
                        "budget": budget,
                        "method": method,
                        "n": len(values),
                        "mean_delta_vs_full": statistics.fmean(values) if values else float("nan"),
                        "ci95_low": low,
                        "ci95_high": high,
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "output_change_rate": changed / len(values) if values else float("nan"),
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, aggregates: list[dict[str, Any]], pairs: list[dict[str, Any]], failures: list[str]) -> None:
    lines = [
        "# TopicKV B Sweep Report",
        "",
        f"Audit status: **{'PASS' if not failures else 'FAIL'}**",
        "",
        "MagicPIG and TopicKV rows use per-query-head `B`, candidate multiplier 4, and no global retrieval cap. Full Attention and Naive Offload are B-independent anchors.",
        "",
        "## Aggregate results",
        "",
        "| Benchmark | B | Method | n | Score | Score (%) | Retrieved refs / GQA union rows | Selected refs |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['benchmark']} | {row['budget']} | {row['method']} | {row['n']} | "
            f"{row['mean_score']:.6f} | {row['score_percent']:.2f} | {row['retrieved_refs']} | {row['selected_refs']} |"
        )
    lines.extend(
        [
            "",
            "## Paired deltas versus Full Attention",
            "",
            "| Benchmark | B | Method | n | Mean delta | 95% paired bootstrap CI | W/T/L | Output change |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in pairs:
        lines.append(
            f"| {row['benchmark']} | {row['budget']} | {row['method']} | {row['n']} | "
            f"{row['mean_delta_vs_full']:+.6f} | [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}] | "
            f"{row['wins']}/{row['ties']}/{row['losses']} | {100 * row['output_change_rate']:.1f}% |"
        )
    lines.extend(["", "## Audit failures", ""])
    lines.extend(f"- {failure}" for failure in failures)
    if not failures:
        lines.append("- None.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records, failures = audit(args)
    aggregates = aggregate(records)
    pairs = paired(records)
    write_csv(args.exp_dir / "b_sweep_aggregate.csv", aggregates)
    write_csv(args.exp_dir / "b_sweep_paired.csv", pairs)
    (args.exp_dir / "b_sweep_audit.json").write_text(
        json.dumps({"status": "PASS" if not failures else "FAIL", "failures": failures}, indent=2),
        encoding="utf-8",
    )
    write_report(args.exp_dir / "B_SWEEP_REPORT.md", aggregates, pairs, failures)
    print(json.dumps({"status": "PASS" if not failures else "FAIL", "records": len(records), "failures": failures}, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
