# TopicKV

**Topic-Aware Hierarchical KV Cache Offloading for Long-Context LLM Inference**

TopicKV retrieves a bounded set of CPU-resident keys and values during autoregressive decoding. It combines a shared hierarchy of contiguous token regions, semantic routing, exact query–key reranking, and grouped-query-attention (GQA) deduplication. CPU attention is merged with GPU-local attention over the retained support.

This repository contains the implementation, three-model experiment configurations, tests, and compact numerical records for the ISPA 2026 manuscript. The December 2026 update supersedes the earlier Qwen-only artifact as the main entry point.

## Method

1. Build one shared tree over contiguous offloaded KV blocks, with hidden-state prototypes and layer/head-specific key statistics.
2. Route each decode query through the hierarchy and combine local candidates with a global approximate-search fallback.
3. Rerank candidates with the original query–key scores and select Top-K independently for each query head.
4. Union selected positions across query heads sharing a KV head, then gather each retained KV row for CPU attention.
5. Merge CPU and GPU attention outputs using their log-sum-exp states.

![TopicKV CPU–GPU architecture](docs/images/topic_kv_overview_original.png)

![Shared tree construction](docs/images/topic_tree_construction_original.png)

## Reported results

The same 80 prompts from Qasper, 2WikiMQA, HotpotQA, and MultiFieldQA-en are evaluated with three models and six strategies, giving **1,440 runs**. Sparse strategies use 90% prompt-KV offloading and K = 4 selections per query head.

| Model | Full Attention macro F1 | TopicKV macro F1 | TopicKV rows per decode token | Row reduction vs HNSW |
|---|---:|---:|---:|---:|
| Qwen3-8B | 49.75 | 49.45 | 3,233.49 | 8.37% |
| Llama-3.1-8B-Instruct | 54.58 | 55.00 | 3,216.09 | 4.76% |
| Mistral-7B-Instruct-v0.3 | 42.60 | 43.81 | 3,344.93 | 3.99% |

F1 is on a 0–100 scale. Row counts are post-GQA K/V row pairs summed across layers and KV heads, normalized by decode steps, then averaged within and across tasks. They measure the selected CPU-attention working set. The current prototype does **not** demonstrate an end-to-end latency or GPU peak-memory improvement; construction and search remain substantial costs. The in-house LSH control is inspired by MagicPIG, rather than a reproduction of its complete system.

## Repository layout

```text
program_package/
  source/
    topic_kv/       # hierarchy, routing policies, semantic state and traces
    kv_offload/     # CPU/GPU caches, HNSW index, retrieval and attention merge
    models/         # Qwen, Llama and related decoder adapters
    scripts/        # inference, scoring, summary and audit entry points
    configs/        # frozen three-model, six-strategy experiment manifests
    tests/          # algorithm, budget, scoring and accounting checks
  ENVIRONMENT.md
  README.md
data_package/
  ispa2026/         # current 1,440-run numerical records and summaries
  ...               # preserved earlier Qwen-only experiments
docs/images/        # author-provided method diagrams
```

## Install

Use Python 3.11 or newer. GPU inference requires NVIDIA CUDA and a matching PyTorch build. Prepare PyTorch for your environment, then install from the source directory:

```bash
git clone https://github.com/ArchyixWang/topickv.git
cd topickv/program_package/source
python -m pip install -e ".[test]"
```

FlashInfer is optional; the code includes PyTorch attention and merge fallbacks. Install a CUDA-compatible FlashInfer build separately when using that backend. HNSW requires a C++ build toolchain when no compatible wheel is available. See [environment notes](program_package/ENVIRONMENT.md) for recorded settings and dependency boundaries.

## Run

Prepare a supported model checkpoint and local LongBench JSONL files. From `program_package/source`:

```bash
python scripts/run_cross_task_longbench_matrix.py \
  --manifest configs/qwen_cross_task_b4.json \
  --model-path /path/to/Qwen3-8B \
  --dataset-dir /path/to/LongBench/data \
  --output-dir outputs/qwen \
  --resume
```

Use `configs/llama_cross_task_b4.json` or `configs/mistral_cross_task_b4.json` with the corresponding checkpoint for the other two models. `--only-task qasper` limits a run to one task. Each full manifest runs six strategies over four tasks, with 20 shared prompts per task.

Model weights, tokenizer files, and benchmark datasets are external inputs. Expected dataset filenames and source hashes are documented in the [current data guide](data_package/ispa2026/README.md).

## Inspect results without a GPU

From the repository root, this standard-library-only command validates all 1,440 numerical records and recomputes the main F1 and selected-row results:

```bash
python program_package/source/scripts/summarize_ispa2026.py
```

For installation checks and the CPU test suite:

```bash
cd program_package/source
python -m pytest -q tests
```

See the [program guide](program_package/README.md) for individual entry points and the [validation report](program_package/VALIDATION.md) for checks actually performed during this update. Full GPU inference was not rerun as part of the repository refresh.

## Earlier artifacts

The original budget sweep and semantic-routing ablation remain under `data_package/`. Their original tables, budgets, and experiment identifiers belong to the earlier Qwen-only experiments. Use `data_package/ispa2026/` and `source/configs/` for the current three-model manuscript results.
