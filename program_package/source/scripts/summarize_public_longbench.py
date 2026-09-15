"""Summarize public LongBench runs with quality and retriever metrics."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap_ci(values: list[float], seed: int, samples: int = 2000) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = []
    n = len(values)
    for _ in range(samples):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        means.append(statistics.mean(draw))
    means.sort()
    lo = means[int(0.025 * (samples - 1))]
    hi = means[int(0.975 * (samples - 1))]
    return lo, hi


def summarize(
    exp_dir: Path,
    bootstrap_samples: int,
    seed: int,
    complete_samples_only: bool = False,
) -> list[dict[str, Any]]:
    score_path = exp_dir / "public_summary.longbench_official.json"
    if not score_path.exists():
        score_path = exp_dir / "public_summary.json"
    if score_path.exists():
        rows = json.loads(score_path.read_text(encoding="utf-8"))
    else:
        rows = []
        for score_file in sorted(exp_dir.glob("sample*__*/public_score.json")):
            rows.append(load_json(score_file))
        if not rows:
            raise SystemExit(f"Missing public summary or per-run scores in {exp_dir}")
    by_strategy: dict[str, list[dict[str, Any]]] = {}
    if complete_samples_only:
        strategies = {str(row["strategy"]) for row in rows}
        by_sample: dict[int, set[str]] = {}
        for row in rows:
            by_sample.setdefault(int(row["sample_index"]), set()).add(str(row["strategy"]))
        complete_samples = {
            sample_idx
            for sample_idx, present in by_sample.items()
            if strategies.issubset(present)
        }
        rows = [
            row for row in rows if int(row["sample_index"]) in complete_samples
        ]

    for row in rows:
        by_strategy.setdefault(str(row["strategy"]), []).append(row)

    baseline_name = "full_attention" if "full_attention" in by_strategy else "original"
    baseline_by_sample = {
        int(row["sample_index"]): float(
            row.get("longbench_score", row.get("token_f1", 0.0))
        )
        for row in by_strategy.get(baseline_name, [])
    }

    out: list[dict[str, Any]] = []
    baseline_refs: float | None = None
    baseline_search: float | None = None
    for strategy, strategy_rows in sorted(by_strategy.items()):
        scores = [
            float(row.get("longbench_score", row.get("token_f1", 0.0)))
            for row in strategy_rows
        ]
        token_f1s = [float(row.get("token_f1", 0.0)) for row in strategy_rows]
        seconds = [float(row.get("seconds", 0.0)) for row in strategy_rows]
        refs: list[float] = []
        expanded: list[float] = []
        retrieve_seconds: list[float] = []
        search_seconds: list[float] = []
        scheduler_seconds: list[float] = []
        prefill_seconds: list[float] = []
        offload_seconds: list[float] = []
        decode_seconds: list[float] = []
        ttft_seconds: list[float] = []
        end_to_end_seconds: list[float] = []
        prefill_tokens_per_second: list[float] = []
        decode_tokens_per_second: list[float] = []
        gpu_peak_allocated_bytes: list[float] = []
        gpu_peak_reserved_bytes: list[float] = []
        cpu_peak_rss_bytes: list[float] = []

        for row in strategy_rows:
            run_dir = exp_dir / f"sample{int(row['sample_index']):03d}__{strategy}"
            summary_path = run_dir / "summary.json"
            if not summary_path.exists():
                continue
            summary = load_json(summary_path)
            perf = summary.get("retriever_perf") or {}
            if "retrieved_token_refs" in perf:
                refs.append(float(perf["retrieved_token_refs"]))
            if "expanded_candidate_refs" in perf:
                expanded.append(float(perf["expanded_candidate_refs"]))
            if "total_retrieve_seconds" in perf:
                retrieve_seconds.append(float(perf["total_retrieve_seconds"]))
            if "search_seconds" in perf:
                search_seconds.append(float(perf["search_seconds"]))
            if "scheduler_seconds" in perf:
                scheduler_seconds.append(float(perf["scheduler_seconds"]))
            if "prefill_seconds" in summary:
                prefill_seconds.append(float(summary["prefill_seconds"]))
            if "offload_seconds" in summary:
                offload_seconds.append(float(summary["offload_seconds"]))
            if "decode_seconds" in summary:
                decode_seconds.append(float(summary["decode_seconds"]))
            if summary.get("time_to_first_token_seconds") is not None:
                ttft_seconds.append(float(summary["time_to_first_token_seconds"]))
            if summary.get("end_to_end_seconds") is not None:
                end_to_end_seconds.append(float(summary["end_to_end_seconds"]))
            if summary.get("prefill_tokens_per_second") is not None:
                prefill_tokens_per_second.append(
                    float(summary["prefill_tokens_per_second"])
                )
            if summary.get("tokens_per_second") is not None:
                decode_tokens_per_second.append(float(summary["tokens_per_second"]))
            if summary.get("gpu_peak_memory_allocated_bytes") is not None:
                gpu_peak_allocated_bytes.append(
                    float(summary["gpu_peak_memory_allocated_bytes"])
                )
            if summary.get("gpu_peak_memory_reserved_bytes") is not None:
                gpu_peak_reserved_bytes.append(
                    float(summary["gpu_peak_memory_reserved_bytes"])
                )
            if summary.get("cpu_peak_rss_bytes") is not None:
                cpu_peak_rss_bytes.append(float(summary["cpu_peak_rss_bytes"]))

        median_refs = statistics.median(refs) if refs else 0.0
        median_search = statistics.median(search_seconds) if search_seconds else 0.0
        if strategy == baseline_name:
            baseline_refs = median_refs
            baseline_search = median_search

        score_ci_low, score_ci_high = bootstrap_ci(
            scores, seed + len(out), bootstrap_samples
        )
        paired_deltas = [
            float(row.get("longbench_score", row.get("token_f1", 0.0)))
            - baseline_by_sample[int(row["sample_index"])]
            for row in strategy_rows
            if int(row["sample_index"]) in baseline_by_sample
        ]
        delta_ci_low, delta_ci_high = bootstrap_ci(
            paired_deltas, seed + 10_000 + len(out), bootstrap_samples
        )
        out.append(
            {
                "strategy": strategy,
                "n": len(strategy_rows),
                "mean_longbench_score": statistics.mean(scores) if scores else 0.0,
                "longbench_score_ci95_low": score_ci_low,
                "longbench_score_ci95_high": score_ci_high,
                "paired_n_vs_original": len(paired_deltas),
                "mean_paired_delta_vs_original": (
                    statistics.mean(paired_deltas) if paired_deltas else 0.0
                ),
                "paired_delta_ci95_low": delta_ci_low,
                "paired_delta_ci95_high": delta_ci_high,
                "wins_vs_original": sum(delta > 1e-12 for delta in paired_deltas),
                "ties_vs_original": sum(abs(delta) <= 1e-12 for delta in paired_deltas),
                "losses_vs_original": sum(delta < -1e-12 for delta in paired_deltas),
                "mean_token_f1": statistics.mean(token_f1s) if token_f1s else 0.0,
                "median_total_seconds": statistics.median(seconds) if seconds else 0.0,
                "median_prefill_seconds": (
                    statistics.median(prefill_seconds) if prefill_seconds else 0.0
                ),
                "median_offload_seconds": (
                    statistics.median(offload_seconds) if offload_seconds else 0.0
                ),
                "median_decode_seconds": (
                    statistics.median(decode_seconds) if decode_seconds else 0.0
                ),
                "median_ttft_seconds": (
                    statistics.median(ttft_seconds) if ttft_seconds else 0.0
                ),
                "median_end_to_end_seconds": (
                    statistics.median(end_to_end_seconds)
                    if end_to_end_seconds
                    else 0.0
                ),
                "median_prefill_tokens_per_second": (
                    statistics.median(prefill_tokens_per_second)
                    if prefill_tokens_per_second
                    else 0.0
                ),
                "median_decode_tokens_per_second": (
                    statistics.median(decode_tokens_per_second)
                    if decode_tokens_per_second
                    else 0.0
                ),
                "median_gpu_peak_allocated_bytes": (
                    statistics.median(gpu_peak_allocated_bytes)
                    if gpu_peak_allocated_bytes
                    else 0.0
                ),
                "median_gpu_peak_reserved_bytes": (
                    statistics.median(gpu_peak_reserved_bytes)
                    if gpu_peak_reserved_bytes
                    else 0.0
                ),
                "median_cpu_peak_rss_bytes": (
                    statistics.median(cpu_peak_rss_bytes)
                    if cpu_peak_rss_bytes
                    else 0.0
                ),
                "median_retrieved_refs": median_refs,
                "median_expanded_refs": statistics.median(expanded) if expanded else 0.0,
                "median_retrieve_seconds": (
                    statistics.median(retrieve_seconds) if retrieve_seconds else 0.0
                ),
                "median_search_seconds": median_search,
                "median_scheduler_seconds": (
                    statistics.median(scheduler_seconds) if scheduler_seconds else 0.0
                ),
            }
        )

    if baseline_refs and baseline_refs > 0:
        for row in out:
            row["retrieved_ref_reduction_vs_original"] = (
                1.0 - float(row["median_retrieved_refs"]) / baseline_refs
            )
    if baseline_search and baseline_search > 0:
        for row in out:
            row["search_reduction_vs_original"] = (
                1.0 - float(row["median_search_seconds"]) / baseline_search
            )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument(
        "--complete-samples-only",
        action="store_true",
        help="For partial runs, keep only sample ids that have every observed strategy.",
    )
    args = parser.parse_args()

    rows = summarize(
        args.exp_dir,
        args.bootstrap_samples,
        args.seed,
        complete_samples_only=args.complete_samples_only,
    )
    (args.exp_dir / "aggregate.quality_system.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(args.exp_dir / "aggregate.quality_system.csv", rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
