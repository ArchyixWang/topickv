"""Run a manifest-defined system matrix in isolated Python processes."""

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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def build_command(
    manifest: dict[str, Any],
    model_path: str,
    prompt_path: Path,
    strategy: dict[str, Any],
    output_dir: Path,
) -> list[str]:
    settings = manifest["settings"]
    command = [
        sys.executable,
        "scripts/run_topic_trace.py",
        "--model-family",
        str(manifest["model_family"]),
        "--model-path",
        model_path,
        "--dtype",
        str(manifest["dtype"]),
        "--prompt-file",
        str(prompt_path),
        "--output-dir",
        str(output_dir),
        "--max-new-tokens",
        str(settings["max_new_tokens"]),
        "--max-seq-len",
        str(settings["max_seq_len"]),
        "--offload-ratio",
        str(settings["offload_ratio"]),
        "--top-k-per-head",
        str(settings["top_k_per_head"]),
        "--hnsw-m",
        str(settings["hnsw_m"]),
        "--hnsw-ef-search",
        str(settings["hnsw_ef_search"]),
        "--hnsw-random-seed",
        str(settings.get("hnsw_random_seed", 100)),
        "--hnsw-num-threads",
        str(settings.get("hnsw_num_threads", 1)),
        "--hnsw-build-workers",
        str(
            strategy.get(
                "hnsw_build_workers", settings.get("hnsw_build_workers", 1)
            )
        ),
        "--segment-size",
        str(strategy.get("segment_size", settings["segment_size"])),
        "--topic-top-m",
        str(strategy.get("topic_top_m", settings["topic_top_m"])),
        "--scheduler",
        str(strategy["scheduler"]),
        "--candidate-multiplier",
        str(strategy["candidate_multiplier"]),
        "--max-retrieved-tokens",
        str(strategy["max_retrieved_tokens"]),
        "--seed",
        str(settings["seed"]),
    ]
    if int(settings.get("warmup_tokens", 0)) > 0:
        command.extend(["--warmup-tokens", str(settings["warmup_tokens"])])
    if settings.get("ignore_eos", False):
        command.append("--ignore-eos")
    return command


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    execution_path = args.output_dir / "execution_manifest.json"
    previous_runs: dict[str, dict[str, Any]] = {}
    if args.resume and execution_path.exists():
        previous_execution = json.loads(execution_path.read_text(encoding="utf-8"))
        previous_runs = {
            str(row["run_name"]): row for row in previous_execution.get("runs", [])
        }
    execution: dict[str, Any] = {
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "model_path": args.model_path,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "runs": [],
    }

    for prompt in manifest["prompts"]:
        prompt_path = (manifest_path.parent / prompt["file"]).resolve()
        for strategy in manifest["strategies"]:
            for repetition in range(1, int(manifest["repetitions"]) + 1):
                run_name = (
                    f"{prompt['name']}__{strategy['name']}__rep{repetition:02d}"
                )
                run_dir = args.output_dir / run_name
                summary_path = run_dir / "summary.json"
                command = build_command(
                    manifest, args.model_path, prompt_path, strategy, run_dir
                )
                record = {
                    "run_name": run_name,
                    "prompt": prompt["name"],
                    "strategy": strategy["name"],
                    "repetition": repetition,
                    "command": command,
                }
                if args.resume and summary_path.exists():
                    previous = previous_runs.get(run_name, {})
                    for key in ("started_at", "wall_seconds", "returncode"):
                        if key in previous:
                            record[key] = previous[key]
                    record["status"] = "existing"
                    execution["runs"].append(record)
                    continue

                run_dir.mkdir(parents=True, exist_ok=True)
                record["started_at"] = datetime.now(timezone.utc).isoformat()
                t0 = time.perf_counter()
                with (run_dir / "process.log").open("w", encoding="utf-8") as log:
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
                execution["runs"].append(record)
                execution_path.write_text(
                    json.dumps(execution, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                if completed.returncode != 0:
                    raise SystemExit(
                        f"Run {run_name} failed with return code {completed.returncode}"
                    )

    execution["finished_at"] = datetime.now(timezone.utc).isoformat()
    execution_path.write_text(
        json.dumps(execution, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
