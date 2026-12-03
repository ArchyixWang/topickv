# Environment and experiment settings

## Current three-model experiments

The current manuscript uses Qwen3-8B, Llama-3.1-8B-Instruct, and Mistral-7B-Instruct-v0.3. The frozen manifests are in `source/configs/`.

| Setting | Recorded value |
|---|---|
| GPU | NVIDIA RTX 3090, 24 GiB |
| Model dtype | BF16 |
| Batch size | 1 |
| Maximum sequence length | 8,192 tokens |
| Maximum generation length | 48 tokens, stopping at EOS |
| Prompt-KV offload ratio | 0.9, except Full Attention |
| Sparse selection budget | K = 4 per query head |
| Candidate multiplier | 4 for HNSW, LSH, Flat-Page and TopicKV |
| Shared tree leaf size | 64 tokens |
| Maximum accepted region size | 256 tokens |
| Local scan fraction | 0.25 |
| TopicKV global-fallback fraction | 0.5 |
| Matrix seed | 20261006 |

The selected-row metric divides accumulated post-GQA K/V row pairs by `generated_tokens - 1`, the number of subsequent decode steps. Task means receive equal weight in the reported macro result.

## Software

The source requires Python >=3.11. `source/pyproject.toml` declares runtime dependencies including PyTorch >=2.6.0 and Transformers >=4.57.3. These are compatibility requirements, not an exact lockfile for the historical experiment environment.

FlashInfer is optional. Its absence or unsupported hardware selects the PyTorch attention and merge fallback paths. Install an appropriate CUDA build if using FlashInfer, and compare timings only with the same backend and hardware configuration. The prototype currently does not demonstrate a latency or GPU peak-memory advantage.

## External inputs

Model checkpoints, tokenizer files, LongBench data, CUDA drivers and CUDA-specific binary packages are not included. HNSW source builds require a working C++ compiler. Full inference needs a GPU environment; compact numerical-result inspection uses only Python's standard library.

## Historical environment record

The earlier Qwen-only artifact recorded PyTorch 2.6.0+cu124, CUDA 12.4 and semantic-routing-ablation seed 20260811. Those settings describe the earlier experiment and are not an exact software lock for all three current models.
