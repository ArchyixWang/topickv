# TopicKV Python source

This directory contains the `hikv` Python package and the TopicKV experiment entry points.

```bash
python -m pip install -e ".[test]"
python -m pytest -q tests
python scripts/run_cross_task_longbench_matrix.py --help
```

Prepare a CUDA-compatible PyTorch environment before GPU inference. FlashInfer is optional and should be installed for the actual CUDA configuration when needed. See [the main README](../../README.md), [program guide](../README.md), and [environment notes](../ENVIRONMENT.md) for configurations, model compatibility and benchmark instructions.
