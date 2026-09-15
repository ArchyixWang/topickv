# Recorded Experiment Environment

The frozen per-run metadata records the following environment for the TopicKV
experiments:

- model: Qwen3-8B;
- dtype: bfloat16;
- GPU: NVIDIA GeForce RTX 3090;
- PyTorch: 2.6.0+cu124;
- CUDA runtime: 12.4;
- maximum sequence length: 8192 tokens;
- maximum generation length: 48 tokens;
- KV-cache offload ratio: 0.9;
- timing: CUDA-synchronized;
- primary frozen budget: B=4 per query head;
- candidate multiplier: 4;
- seed: 20260811 for the four-task semantic-routing ablation.

The packaged source supports Python >=3.11 as declared in `pyproject.toml`.
Exact low-level timing is environment-sensitive and should not be
compared across different GPUs, CUDA/PyTorch builds, CPU-memory systems, or
scheduler configurations.

External resources not distributed in this package:

- the Qwen3-8B model checkpoint and tokenizer;
- LongBench dataset files;
- CUDA toolkit/driver and compatible FlashInfer wheels.
