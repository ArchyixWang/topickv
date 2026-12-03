"""Summarize isolated system-performance matrix runs."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def summarize(exp_dir: Path) -> list[dict[str, Any]]:
    execution = json.loads(
        (exp_dir / "execution_manifest.json").read_text(encoding="utf-8")
    )
    manifest = execution["manifest"]
    out: list[dict[str, Any]] = []
    baselines: dict[str, dict[str, Any]] = {}

    for prompt in manifest["prompts"]:
        for strategy in manifest["strategies"]:
            summaries = []
            run_metas = []
            wall_seconds = []
            for repetition in range(1, int(manifest["repetitions"]) + 1):
                run_name = (
                    f"{prompt['name']}__{strategy['name']}__rep{repetition:02d}"
                )
                run_dir = exp_dir / run_name
                summaries.append(
                    json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                )
                run_metas.append(
                    json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
                )
                record = next(
                    row for row in execution["runs"] if row["run_name"] == run_name
                )
                if record.get("wall_seconds") is not None:
                    wall_seconds.append(float(record["wall_seconds"]))

            def values(key: str) -> list[float]:
                return [float(row[key]) for row in summaries if row.get(key) is not None]

            def perf_values(key: str) -> list[float]:
                return [
                    float(row["retriever_perf"][key])
                    for row in summaries
                    if (row.get("retriever_perf") or {}).get(key) is not None
                ]

            def nested_values(group: str, key: str) -> list[float]:
                return [
                    float(row[group][key])
                    for row in summaries
                    if (row.get(group) or {}).get(key) is not None
                ]

            refs = [
                float((row.get("retriever_perf") or {}).get("retrieved_token_refs", 0))
                for row in summaries
            ]
            expanded_refs = perf_values("expanded_candidate_refs")
            prompt_token_counts = [
                int(summary.get("prompt_tokens", meta["num_prompt_tokens"]))
                for summary, meta in zip(summaries, run_metas)
            ]
            # The timed decode loop starts after the first token (TTFT).
            decode_rates = [
                max(int(row.get("generated_tokens", 0)) - 1, 0)
                / float(row["decode_seconds"])
                for row in summaries
                if row.get("decode_seconds") is not None
                and float(row["decode_seconds"]) > 0
            ]
            row = {
                "prompt": prompt["name"],
                "strategy": strategy["name"],
                "n": len(summaries),
                "prompt_tokens": int(median(prompt_token_counts)),
                "manifest_prompt_tokens": int(prompt["prompt_tokens"]),
                "median_process_wall_seconds": median(wall_seconds),
                "median_warmup_seconds": median(values("warmup_seconds")),
                "median_ttft_seconds": median(values("time_to_first_token_seconds")),
                "median_prefill_seconds": median(values("prefill_seconds")),
                "median_offload_seconds": median(values("offload_seconds")),
                "median_offload_gather_d2h_seconds": median(
                    nested_values("offload_perf", "offload_gather_d2h_seconds")
                ),
                "median_cpu_cache_store_seconds": median(
                    nested_values("offload_perf", "cpu_cache_store_seconds")
                ),
                "median_index_build_seconds": median(
                    nested_values("offload_perf", "index_build_seconds")
                ),
                "median_index_build_calls": median(
                    nested_values("offload_perf", "index_build_calls")
                ),
                "median_index_input_gib": median(
                    nested_values("offload_perf", "index_input_bytes")
                )
                / (1024**3),
                "median_offload_d2h_payload_gib": median(
                    nested_values("pcie_transfer", "offload_d2h_payload_bytes")
                )
                / (1024**3),
                "median_decode_query_d2h_payload_mib": median(
                    nested_values(
                        "pcie_transfer", "decode_query_d2h_payload_bytes"
                    )
                )
                / (1024**2),
                "median_decode_result_h2d_payload_mib": median(
                    nested_values(
                        "pcie_transfer", "decode_result_h2d_payload_bytes"
                    )
                )
                / (1024**2),
                "median_total_pcie_payload_gib": median(
                    nested_values("pcie_transfer", "total_payload_bytes")
                )
                / (1024**3),
                "median_decode_seconds": median(values("decode_seconds")),
                "median_end_to_end_seconds": median(values("end_to_end_seconds")),
                "median_prefill_tokens_per_second": median(
                    values("prefill_tokens_per_second")
                ),
                "median_decode_tokens_per_second": median(decode_rates),
                "median_gpu_peak_allocated_gib": median(
                    values("gpu_peak_memory_allocated_bytes")
                )
                / (1024**3),
                "median_gpu_peak_reserved_gib": median(
                    values("gpu_peak_memory_reserved_bytes")
                )
                / (1024**3),
                "median_cpu_peak_rss_gib": median(values("cpu_peak_rss_bytes"))
                / (1024**3),
                "median_retrieved_refs": median(refs),
                "median_expanded_candidate_refs": median(expanded_refs),
                "median_query_copy_seconds": median(
                    perf_values("query_copy_seconds")
                ),
                "median_search_seconds": median(perf_values("search_seconds")),
                "median_scheduler_seconds": median(
                    perf_values("scheduler_seconds")
                ),
                "median_cache_fetch_seconds": median(
                    perf_values("cache_fetch_seconds")
                ),
                "median_postprocess_seconds": median(
                    perf_values("postprocess_seconds")
                ),
                "median_total_retrieve_seconds": median(
                    perf_values("total_retrieve_seconds")
                ),
            }
            out.append(row)
            if strategy["name"] == "original":
                baselines[str(prompt["name"])] = row

    for row in out:
        baseline = baselines[row["prompt"]]
        baseline_refs = float(baseline["median_retrieved_refs"])
        row["retrieved_ref_reduction_vs_original"] = (
            1.0 - float(row["median_retrieved_refs"]) / baseline_refs
            if baseline_refs > 0
            else 0.0
        )
        for metric in (
            "median_ttft_seconds",
            "median_decode_seconds",
            "median_end_to_end_seconds",
            "median_total_retrieve_seconds",
        ):
            current = float(row[metric])
            row[metric.replace("median_", "speedup_")] = (
                float(baseline[metric]) / current if current > 0 else 0.0
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.exp_dir)
    (args.exp_dir / "aggregate.system.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.exp_dir / "aggregate.system.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
