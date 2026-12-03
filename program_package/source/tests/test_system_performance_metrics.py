from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_system_performance_matrix.py"
SPEC = importlib.util.spec_from_file_location("system_summary", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

RUNNER_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_system_performance_matrix.py"
RUNNER_SPEC = importlib.util.spec_from_file_location("system_runner", RUNNER_SCRIPT)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(RUNNER)


class SystemPerformanceMetricsTest(unittest.TestCase):
    def test_offload_and_pcie_medians(self) -> None:
        gib = 1024**3
        mib = 1024**2
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = {
                "repetitions": 3,
                "prompts": [{"name": "short", "prompt_tokens": 100}],
                "strategies": [{"name": "original"}],
            }
            execution = {"manifest": manifest, "runs": []}
            for repetition in range(1, 4):
                run_name = f"short__original__rep{repetition:02d}"
                run_dir = root / run_name
                run_dir.mkdir()
                offload_bytes = repetition * gib
                query_bytes = repetition * mib
                result_bytes = repetition * 2 * mib
                summary = {
                    "prompt_tokens": 100,
                    "warmup_seconds": 1.0,
                    "time_to_first_token_seconds": 2.0,
                    "prefill_seconds": 1.0,
                    "offload_seconds": 6.0,
                    "decode_seconds": 3.0,
                    "end_to_end_seconds": 5.0,
                    "prefill_tokens_per_second": 100.0,
                    "generated_tokens": 4,
                    "gpu_peak_memory_allocated_bytes": gib,
                    "gpu_peak_memory_reserved_bytes": gib,
                    "cpu_peak_rss_bytes": gib,
                    "offload_perf": {
                        "offload_gather_d2h_seconds": float(repetition),
                        "cpu_cache_store_seconds": repetition / 10,
                        "index_build_seconds": float(repetition + 3),
                        "index_build_calls": 8,
                        "index_input_bytes": repetition * gib,
                    },
                    "pcie_transfer": {
                        "offload_d2h_payload_bytes": offload_bytes,
                        "decode_query_d2h_payload_bytes": query_bytes,
                        "decode_result_h2d_payload_bytes": result_bytes,
                        "total_payload_bytes": offload_bytes
                        + query_bytes
                        + result_bytes,
                    },
                    "retriever_perf": {
                        "retrieved_token_refs": 10,
                        "expanded_candidate_refs": 20,
                        "query_copy_seconds": 0.1,
                        "search_seconds": 0.2,
                        "scheduler_seconds": 0.0,
                        "cache_fetch_seconds": 0.1,
                        "postprocess_seconds": 0.1,
                        "total_retrieve_seconds": 0.5,
                    },
                }
                (run_dir / "summary.json").write_text(json.dumps(summary))
                (run_dir / "run_meta.json").write_text(
                    json.dumps({"num_prompt_tokens": 100})
                )
                execution["runs"].append(
                    {"run_name": run_name, "wall_seconds": float(repetition)}
                )

            (root / "execution_manifest.json").write_text(json.dumps(execution))
            row = MODULE.summarize(root)[0]

            self.assertEqual(row["median_offload_gather_d2h_seconds"], 2.0)
            self.assertEqual(row["median_cpu_cache_store_seconds"], 0.2)
            self.assertEqual(row["median_index_build_seconds"], 5.0)
            self.assertEqual(row["median_index_build_calls"], 8.0)
            self.assertEqual(row["median_index_input_gib"], 2.0)
            self.assertEqual(row["median_offload_d2h_payload_gib"], 2.0)
            self.assertEqual(row["median_decode_query_d2h_payload_mib"], 2.0)
            self.assertEqual(row["median_decode_result_h2d_payload_mib"], 4.0)
            self.assertEqual(
                row["median_total_pcie_payload_gib"],
                (2 * gib + 6 * mib) / gib,
            )

    def test_resume_preserves_wall_seconds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "manifest.json"
            manifest = {
                "model_family": "qwen",
                "dtype": "float16",
                "repetitions": 1,
                "prompts": [{"name": "short", "file": "prompt.txt"}],
                "strategies": [
                    {
                        "name": "original",
                        "scheduler": "original",
                        "candidate_multiplier": 1,
                        "max_retrieved_tokens": 0,
                    }
                ],
                "settings": {
                    "max_new_tokens": 1,
                    "max_seq_len": 32,
                    "offload_ratio": 0.5,
                    "top_k_per_head": 1,
                    "hnsw_m": 4,
                    "hnsw_ef_search": 4,
                    "segment_size": 8,
                    "topic_top_m": 1,
                    "seed": 1,
                },
            }
            manifest_path.write_text(json.dumps(manifest))
            (root / "prompt.txt").write_text("test")
            output_dir = root / "out"
            run_dir = output_dir / "short__original__rep01"
            run_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text("{}")
            execution_path = output_dir / "execution_manifest.json"
            execution_path.write_text(
                json.dumps(
                    {
                        "runs": [
                            {
                                "run_name": "short__original__rep01",
                                "wall_seconds": 12.5,
                                "returncode": 0,
                            }
                        ]
                    }
                )
            )
            argv = [
                "run_system_performance_matrix.py",
                "--manifest",
                str(manifest_path),
                "--model-path",
                "/model",
                "--output-dir",
                str(output_dir),
                "--resume",
            ]
            with mock.patch("sys.argv", argv):
                RUNNER.main()
            execution = json.loads(execution_path.read_text())
            self.assertEqual(execution["runs"][0]["status"], "existing")
            self.assertEqual(execution["runs"][0]["wall_seconds"], 12.5)
            self.assertEqual(execution["runs"][0]["returncode"], 0)

    def test_strategy_overrides_hnsw_build_workers(self) -> None:
        manifest = {
            "model_family": "qwen",
            "dtype": "float16",
            "settings": {
                "max_new_tokens": 1,
                "max_seq_len": 32,
                "offload_ratio": 0.5,
                "top_k_per_head": 1,
                "hnsw_m": 4,
                "hnsw_ef_search": 4,
                "hnsw_num_threads": 1,
                "hnsw_build_workers": 1,
                "segment_size": 8,
                "topic_top_m": 1,
                "seed": 1,
            },
        }
        strategy = {
            "scheduler": "original",
            "candidate_multiplier": 1,
            "max_retrieved_tokens": 0,
            "hnsw_build_workers": 8,
            "segment_size": 128,
            "topic_top_m": 4,
        }
        command = RUNNER.build_command(
            manifest, "/model", Path("prompt.txt"), strategy, Path("out")
        )
        worker_arg = command.index("--hnsw-build-workers")
        self.assertEqual(command[worker_arg + 1], "8")
        segment_arg = command.index("--segment-size")
        self.assertEqual(command[segment_arg + 1], "128")
        topic_arg = command.index("--topic-top-m")
        self.assertEqual(command[topic_arg + 1], "4")


if __name__ == "__main__":
    unittest.main()
