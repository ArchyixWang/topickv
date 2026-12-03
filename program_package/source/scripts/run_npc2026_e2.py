"""Run the NPC 2026 cross-task baseline matrix with frozen E1 samples.

The TopicKV cell is copied from the audited E1 archive.  The four new cells
are executed by the normal LongBench runner, with an optional per-strategy
offload ratio encoded in the strategy specification.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NEW_STRATEGIES = (
    "full_attention:original:1:0:tf_cosine:1.0:0.0",
    "naive_offload:naive_offload:1:0:tf_cosine:1.0:0.9",
    "magicpig_l8_k90:magicpig_l8_k90:4:0:tf_cosine:1.0:0.9",
    "hnsw_control:protected_ranked:1:0:tf_cosine:1.0:0.9",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--e1-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only-task", action="append", default=None)
    return parser.parse_args()


def run_task(
    manifest: dict[str, Any],
    task: dict[str, Any],
    args: argparse.Namespace,
    task_output: Path,
) -> None:
    settings = manifest["settings"]
    command = [
        sys.executable,
        "scripts/run_public_longbench.py",
        "--model-path",
        args.model_path,
        "--output-dir",
        str(task_output),
        "--local-jsonl",
        str((args.dataset_dir / task["dataset_file"]).resolve()),
        "--task",
        str(task["name"]),
        "--num-samples",
        str(task["num_samples"]),
        "--source-indices",
        ",".join(str(value) for value in task["source_indices"]),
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
        "--topic-scorer",
        "tf_cosine",
        "--seed",
        str(settings["seed"]),
        "--skip-truncated",
    ]
    for raw in DEFAULT_NEW_STRATEGIES:
        command.extend(["--strategy", raw])
    if args.resume:
        command.append("--resume")
    log_mode = "a" if args.resume else "w"
    with (task_output / "process.log").open(log_mode, encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise SystemExit(f"Task {task['name']} failed with return code {completed.returncode}")


def copy_topic_cell(e1_task: Path, task_output: Path, count: int) -> None:
    for sample_index in range(count):
        source = e1_task / f"sample{sample_index:03d}__topic_kv"
        target = task_output / source.name
        if not source.is_dir():
            raise FileNotFoundError(source)
        shutil.copytree(source, target, copy_function=os.link)


def merge_topic_rows(task_output: Path, e1_task: Path) -> None:
    new_rows = json.loads((task_output / "public_summary.json").read_text(encoding="utf-8"))
    topic_rows = json.loads((e1_task / "public_summary.json").read_text(encoding="utf-8"))
    topic_rows = [row for row in topic_rows if row.get("strategy") == "topic_kv"]
    if len(topic_rows) != len({row["sample_index"] for row in topic_rows}):
        raise ValueError(f"duplicate TopicKV rows in {e1_task}")
    merged = topic_rows + new_rows
    merged.sort(key=lambda row: (int(row["sample_index"]), str(row["strategy"])))
    (task_output / "public_summary.json").write_text(
        json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    status = json.loads((task_output / "run_status.json").read_text(encoding="utf-8"))
    status["num_results"] = len(merged)
    status["reused_strategies"] = ["topic_kv"]
    (task_output / "run_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.output_dir.exists() and not args.resume:
        raise SystemExit(f"Refusing to reuse existing output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    e1_dir = args.e1_dir.resolve()
    execution: dict[str, Any] = {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "model_path": args.model_path,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "e1_dir": str(e1_dir),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "selected_tasks": [str(task["name"]) for task in manifest["tasks"]],
        "reused_strategies": ["topic_kv"],
        "tasks": [],
    }
    (args.output_dir / "execution_manifest.json").write_text(
        json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    requested = set(args.only_task or [])
    tasks = [task for task in manifest["tasks"] if not requested or task["name"] in requested]
    if requested - {task["name"] for task in tasks}:
        raise SystemExit(f"Unknown tasks: {sorted(requested - {task['name'] for task in tasks})}")
    manifest = {**manifest, "tasks": tasks}
    execution["manifest"] = manifest
    execution["selected_tasks"] = [str(task["name"]) for task in tasks]
    (args.output_dir / "execution_manifest.json").write_text(
        json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for task in tasks:
        task_output = args.output_dir / str(task["name"])
        task_output.mkdir(parents=True, exist_ok=True)
        if not args.resume:
            copy_topic_cell(e1_dir / str(task["name"]), task_output, int(task["num_samples"]))
        run_task(manifest, task, args, task_output)
        merge_topic_rows(task_output, e1_dir / str(task["name"]))
        execution["tasks"].append(
            {"task": task["name"], "status": "completed", "returncode": 0}
        )
        (args.output_dir / "execution_manifest.json").write_text(
            json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    execution["finished_at"] = datetime.now(timezone.utc).isoformat()
    (args.output_dir / "execution_manifest.json").write_text(
        json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for task in tasks:
        task_output = args.output_dir / str(task["name"])
        subprocess.run(
            [
                sys.executable,
                "scripts/summarize_public_longbench.py",
                "--exp-dir",
                str(task_output),
                "--bootstrap-samples",
                str(manifest["settings"]["bootstrap_samples"]),
                "--seed",
                str(manifest["settings"]["seed"]),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
    subprocess.run(
        [sys.executable, "scripts/summarize_cross_task_longbench.py", "--exp-dir", str(args.output_dir)],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
