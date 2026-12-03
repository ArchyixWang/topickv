# Repository update validation — December 3, 2026

- Core Python modules in `topic_kv/`, `kv_offload/` and `models/` are byte-identical to the latest local manuscript implementation.
- 54 existing CPU tests passed: tree/routing, policy, lexical-topic behavior, budget conversion, system metric accounting, archived-path resolution, and both historical/current ablation-summary helpers.
- All Python sources parse, local module dependencies resolve, and README links and package metadata are checked.
- The new standard-library result inspector validates 1,440 run identities, shared prompt sets, complete model/strategy/task coverage, consistent within-model truncation, and decode-step row normalization.
- Recomputed task-macro F1 and post-GQA row counts agree with the existing audited cross-model summaries for all 18 model/strategy combinations. The three TopicKV row reductions reproduce 8.37%, 4.76% and 3.99%.
- No GPU inference or complete benchmark matrix was rerun for this update.

The local Windows validation environment has PyTorch 2.13.0+cpu and Transformers 4.51.3. It is not the experiment runtime or a supported inference environment for the declared Transformers >=4.57.3 requirement. HNSW could not be installed because a Microsoft C++ compiler is unavailable. HNSW-dependent retrieval/cache tests and model-runner scoring tests were therefore not executed locally; the full test command requires the dependencies in `source/pyproject.toml`.

The CPU subset was run from `program_package/source` with:

```bash
python -m pytest -q -p no:cacheprovider tests/test_standalone_topic_kv.py tests/test_model_topic_policy.py tests/test_text_topic.py tests/test_kvpress_budget.py tests/test_system_performance_metrics.py tests/test_compare_topic_kv_snapkv.py tests/test_npc2026_e1a_summary.py tests/test_topickv_e1a_summary.py
```

The `scripts/__init__.py` package marker prevents an unrelated installed `scripts` package from shadowing the local experiment modules. Runtime dependency declarations now include NumPy explicitly, and FlashInfer is an optional installation extra, matching the existing fallback behavior. Algorithm sources and numerical results are unchanged.
