# TopicKV program guide

The current implementation supports Qwen3, Llama, and Mistral experiments. Its core modules are synchronized with the local manuscript implementation as of December 3, 2026. The earlier `run_topickv_e2.py` and related analysis aliases are retained for historical artifacts.

## Install and test

From the repository root:

```bash
cd program_package/source
python -m pip install -e ".[test]"
python -m pytest -q tests
```

`source/README.md` is the package installation entry point. The main project guide is [the root README](../README.md), and recorded settings are in [ENVIRONMENT.md](ENVIRONMENT.md).

## Main entry points

| File under `source/` | Purpose |
|---|---|
| `topic_kv/hierarchical.py` | Shared region tree, semantic/key statistics, routing and candidate generation |
| `kv_offload/retriever.py` | Per-query Top-K selection, GQA union, gather and retrieval accounting |
| `kv_offload/offload_manager.py` | Offload lifecycle, CPU attention and CPU/GPU merge |
| `scripts/run_topic_trace.py` | Single-prompt inference and trace collection |
| `scripts/run_public_longbench.py` | Per-task evaluation using the shared inference path |
| `scripts/run_cross_task_longbench_matrix.py` | Resumable manifest-defined matrix, official scoring and summaries |
| `scripts/score_longbench_official.py` | Task scoring, including LongBench QA F1 |
| `scripts/summarize_ispa2026.py` | CPU-only validation and recomputation from the compact 1,440-run table |
| `scripts/summarize_cross_task_longbench.py` | Task-macro aggregation of newly generated results |
| `scripts/audit_cross_task_longbench.py` | Matrix and configuration checks for newly generated results |

The Mistral-7B experiment uses `--model-family mistral`, handled by the Llama-style decoder path in `run_topic_trace.py`. The separately named `ministral` adapter targets a different model family. Checkpoint compatibility is model-specific.

## Configurations

`source/configs/{qwen,llama,mistral}_cross_task_b4.json` preserve the experiment settings, source indices, and source-dataset hashes. The filenames retain the original experiment identifier `b4`; the selection budget is called **K** in the manuscript and documentation. Provenance paths inside the manifests record the original experiment locations; they are not extra required files for the matrix runner.

The matrix runner expects local `qasper.jsonl`, `2wikimqa.jsonl`, `hotpotqa.jsonl`, and `multifieldqa_en.jsonl` files. Paths passed to `--model-path`, `--dataset-dir`, and `--output-dir` should be absolute.

Source synchronization details and local checks are recorded in [VALIDATION.md](VALIDATION.md). Cluster credentials, remote-management helpers, model weights and generated run directories are outside this program package.
