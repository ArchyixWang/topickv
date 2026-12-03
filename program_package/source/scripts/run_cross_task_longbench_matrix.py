"""Run a resumable manifest-defined LongBench quality matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument(
        "--model-family",
        choices=["qwen", "llama", "mistral", "ministral"],
        default=None,
        help="Override the model family recorded in the manifest.",
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--only-task",
        action="append",
        default=None,
        help="Run only the named manifest task; may be repeated.",
    )
    return parser.parse_args()


def strategy_args(strategy: dict[str, Any]) -> list[str]:
    if strategy["type"] == "fixed":
        fields = [
            "name",
            "scheduler",
            "candidate_multiplier",
            "max_retrieved_tokens",
        ]
        if "topic_scorer" in strategy:
            fields.append("topic_scorer")
        if "topic_protected_fraction" in strategy:
            if "topic_scorer" not in strategy:
                fields.append("topic_scorer")
                strategy = {**strategy, "topic_scorer": "tf_cosine"}
            fields.append("topic_protected_fraction")
        if "offload_ratio" in strategy:
            if "topic_scorer" not in strategy:
                fields.append("topic_scorer")
                strategy = {**strategy, "topic_scorer": "tf_cosine"}
            if "topic_protected_fraction" not in strategy:
                fields.append("topic_protected_fraction")
                strategy = {**strategy, "topic_protected_fraction": 1.0}
            fields.append("offload_ratio")
        value = ":".join(str(strategy[key]) for key in fields)
        return ["--strategy", value]
    if strategy["type"] == "adaptive":
        value = ":".join(
            str(strategy[key])
            for key in ("name", "threshold", "short_budget", "long_budget")
        )
        return ["--adaptive-strategy", value]
    raise ValueError(f"Unknown strategy type: {strategy['type']}")


def build_task_command(
    manifest: dict[str, Any],
    task: dict[str, Any],
    model_path: str,
    dataset_dir: Path,
    task_output: Path,
    resume: bool,
) -> list[str]:
    settings = manifest["settings"]
    model_family = manifest.get("model_family", "qwen")
    command = [
        sys.executable,
        "scripts/run_public_longbench.py",
        "--model-path",
        model_path,
        "--model-family",
        model_family,
        "--output-dir",
        str(task_output),
        "--local-jsonl",
        str((dataset_dir / task["dataset_file"]).resolve()),
        "--task",
        str(task["name"]),
        "--start-index",
        str(task["start_index"]),
        "--scan-samples",
        str(task["scan_samples"]),
        "--num-samples",
        str(task["num_samples"]),
        "--max-prompt-tokens",
        str(settings["max_prompt_tokens"]),
        "--max-new-tokens",
        str(settings["max_new_tokens"]),
        "--max-seq-len",
        str(settings["max_seq_len"]),
        "--dtype",
        str(manifest["dtype"]),
        "--offload-ratio",
        str(settings["offload_ratio"]),
        "--top-k-per-head",
        str(settings["top_k_per_head"]),
        "--topic-leaf-size",
        str(settings["topic_leaf_size"]),
        "--topic-max-region-size",
        str(settings["topic_max_region_size"]),
        "--topic-scan-fraction",
        str(settings["topic_scan_fraction"]),
        "--topic-fallback-fraction",
        str(settings["topic_fallback_fraction"]),
        "--topic-length-penalty",
        str(settings["topic_length_penalty"]),
        "--hnsw-m",
        str(settings["hnsw_m"]),
        "--hnsw-ef-search",
        str(settings["hnsw_ef_search"]),
        "--hnsw-random-seed",
        str(settings["hnsw_random_seed"]),
        "--hnsw-num-threads",
        str(settings["hnsw_num_threads"]),
        "--hnsw-build-workers",
        str(settings.get("hnsw_build_workers", 1)),
        "--segment-size",
        str(settings["segment_size"]),
        "--topic-top-m",
        str(settings["topic_top_m"]),
        "--seed",
        str(settings["seed"]),
    ]
    if task.get("skip_truncated", settings.get("skip_truncated", False)):
        command.append("--skip-truncated")
    if task.get("exclude_indices"):
        command.extend(
            [
                "--exclude-indices",
                ",".join(str(value) for value in task["exclude_indices"]),
            ]
        )
    if task.get("source_indices") is not None:
        command.extend(
            [
                "--source-indices",
                ",".join(str(value) for value in task["source_indices"]),
            ]
        )
    if resume:
        command.append("--resume")
    for strategy in manifest["strategies"]:
        command.extend(strategy_args(strategy))
    return command


def write_execution(path: Path, execution: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.model_family is not None:
        manifest["model_family"] = args.model_family
    args.output_dir.mkdir(parents=True, exist_ok=True)
    execution_path = args.output_dir / "execution_manifest.json"
    execution: dict[str, Any] = {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "model_path": args.model_path,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "tasks": [],
    }
    requested_tasks = set(args.only_task or [])
    tasks = [
        task
        for task in manifest["tasks"]
        if not requested_tasks or str(task["name"]) in requested_tasks
    ]
    missing_tasks = requested_tasks - {str(task["name"]) for task in tasks}
    if missing_tasks:
        raise SystemExit(f"Unknown manifest tasks: {sorted(missing_tasks)}")
    execution["selected_tasks"] = [str(task["name"]) for task in tasks]

    for task in tasks:
        task_output = args.output_dir / str(task["name"])
        task_output.mkdir(parents=True, exist_ok=True)
        command = build_task_command(
            manifest,
            task,
            args.model_path,
            args.dataset_dir,
            task_output,
            args.resume,
        )
        record: dict[str, Any] = {
            "task": task["name"],
            "command": command,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        t0 = time.perf_counter()
        log_mode = "a" if args.resume else "w"
        with (task_output / "process.log").open(log_mode, encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record["wall_seconds"] = time.perf_counter() - t0
        record["returncode"] = completed.returncode
        record["status"] = "completed" if completed.returncode == 0 else "failed"
        execution["tasks"].append(record)
        write_execution(execution_path, execution)
        if completed.returncode != 0:
            raise SystemExit(
                f"Task {task['name']} failed with return code {completed.returncode}"
            )

        scoring_command = [
            sys.executable,
            "scripts/score_longbench_official.py",
            "--exp-dir",
            str(task_output),
            "--task",
            str(task["name"]),
        ]
        with (task_output / "official_scoring.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                scoring_command,
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

        summary_command = [
            sys.executable,
            "scripts/summarize_public_longbench.py",
            "--exp-dir",
            str(task_output),
            "--bootstrap-samples",
            str(manifest["settings"]["bootstrap_samples"]),
            "--seed",
            str(manifest["settings"]["seed"]),
        ]
        with (task_output / "summary.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                summary_command,
                cwd=PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    execution["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_execution(execution_path, execution)
    with (args.output_dir / "cross_task_summary.log").open(
        "w", encoding="utf-8"
    ) as log:
        subprocess.run(
            [
                sys.executable,
                "scripts/summarize_cross_task_longbench.py",
                "--exp-dir",
                str(args.output_dir),
            ],
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
