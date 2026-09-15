# TopicKV Program Package

This package contains only the implementation and experiment code directly used
by TopicKV. General utilities, unrelated model adapters, historical search
scripts, remote-copy helpers, and unrelated baselines are excluded.

## Layout

```text
program_package/
|-- README.md
|-- ENVIRONMENT.md
`-- source/
    |-- pyproject.toml
    |-- topic_kv/       # topic segmentation, policies, trees, and traces
    |-- kv_offload/     # KV storage, indexing, retrieval, and exact merging
    |-- models/         # Qwen3 integration only
    |-- scripts/        # experiment, scoring, summary, and audit entry points
    `-- tests/          # focused TopicKV and retrieval tests
```

## Install

```bash
cd program_package/source
python -m pip install -e .
```

FlashInfer is optional. When it is unavailable or unsupported, the implementation
uses the PyTorch attention and merge paths. Install a CUDA-compatible FlashInfer
build separately when reproducing the accelerated configuration.

## Main experiment entry points

```bash
python scripts/run_topic_trace.py --help
python scripts/run_public_longbench.py --help
python scripts/run_topickv_e2.py --help
```

The packaged runner is intentionally restricted to Qwen3, which is the model
family used for the reported experiments.

## Analysis entry points

```bash
python scripts/score_longbench_official.py --help
python scripts/audit_b_sweep.py --help
python scripts/audit_topickv_e1a.py --help
python scripts/summarize_topickv_e1a.py --help
python scripts/audit_topickv_e2.py --help
python scripts/summarize_topickv_e2.py --help
```

## Tests

After installing `pytest`, run the focused test set with:

```bash
cd program_package/source
python -m pytest -q tests
```

GPU execution still requires the external model checkpoint, benchmark data, and
environment described in `ENVIRONMENT.md`.
