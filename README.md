# TopicKV Data and Program Artifact


This folder contains the compact data and program packages associated with the TopicKV manuscript:

> TopicKV: Topic-Aware Hierarchical KV Cache Offloading for Long-Context LLM Inference

## Package layout

```text
TopicKV_Artifact_20260814/
|-- README.md
|-- data_package/
|   |-- README.md
|   |-- paper_results/
|   |-- budget_sweep_224_runs/
|   `-- semantic_routing_ablation/
`-- program_package/
    |-- README.md
    |-- ENVIRONMENT.md
    `-- source/
```

## Start here

1. Read `data_package/README.md` for the mapping from manuscript results to files and for metric definitions.
2. Read `program_package/README.md` for installation, validation, and GPU experiment entry points.

## Scope

Included:

- the compact source tables used by the manuscript;
- 224 run-level records for the Qasper/MMLU/GSM8K budget sweep;
- score and summary artifacts for the four-task, 80-prompt-pair semantic-routing ablation;
- the TopicKV implementation, its Qwen3 integration, manuscript experiment and analysis scripts, and focused tests.

## Reproducibility boundary

The data package supports aggregate inspection. Full model execution requires an external Qwen3-8B checkpoint, the LongBench datasets, a compatible CUDA/PyTorch environment, and substantial GPU resources.
