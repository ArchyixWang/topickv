# Current ISPA 2026 numerical records

The current matrix contains 3 models x 6 strategies x 4 tasks x 20 prompts = **1,440 runs**. Each model and strategy uses the same 80 source examples. The primary budget is K = 4, with 90% prompt-KV offloading for offloaded strategies.

## Files

| File | Contents |
|---|---|
| `per_run.csv` | One row per model/task/prompt/strategy, with scores, selection counts and measured costs |
| `cross_model_summary.csv` | Task-macro quality/working-set results and median measured costs |
| `cross_model_paired.csv` | Existing paired bootstrap summaries from the frozen matrix |
| `<model>/aggregate.cross_task.json` | Per-model strategy-level quality aggregates |
| `<model>/aggregate.cross_task_tasks.json` | Per-task quality aggregates |
| `gqa_ablation.json` | Fixed-selection, duplicate-inclusive versus coalesced row-request counting ablation |

`per_run.csv` is a compact numerical projection of the audited experiment table. It contains no prompts, model outputs, device identifiers or machine paths. Full inference needs external model and benchmark files; these compact records support numerical inspection rather than a complete replay of all raw artifacts.

## Metrics

- `score`: LongBench QA F1 on a 0–1 scale. The manuscript reports macro F1 multiplied by 100.
- `decode_steps`: `generated_tokens - 1`; the first generated token comes from prefill logits.
- `cpu_kv_rows`: accumulated post-GQA K/V row pairs, summed over layer/head decode calls.
- `cpu_kv_rows_per_decode_token`: `cpu_kv_rows / decode_steps`. Average within each task first, then equally across the four tasks.
- `logical_selected_refs`: query-head selections before GQA union.
- Timing fields are per-request seconds. Allocated-memory/RSS and logical transfer payloads are bytes; these quantities are not interchangeable.
- TopicKV search timing includes an online full-key diagnostic on one KV head per layer; it leaves selection unchanged and is absent from HNSW and Flat-Page. The prototype does not show an end-to-end speedup.
- `magicpig_l8_k90` identifies the in-house LSH control inspired by MagicPIG, not the complete published system.

Run from the repository root:

```bash
python program_package/source/scripts/summarize_ispa2026.py
```

This validates the run count, unique run identities, shared prompt sets, strategy/task coverage and decode normalization, then recomputes the main table. It requires no third-party packages.

## Input provenance

The manifests in `program_package/source/configs/` preserve the 20 source indices per task and SHA-256 hashes of the input JSONL files. Prepare local `qasper.jsonl`, `2wikimqa.jsonl`, `hotpotqa.jsonl`, and `multifieldqa_en.jsonl` files matching those records for the frozen matrix. The three model repositories are recorded in their respective manifests. Mistral truncates eight source prompts at its 8,064-token prompt limit, consistently across all six strategies; Qwen and Llama use the source prompts without truncation. The compact table retains `prompt_truncated` so this boundary can be inspected.

The directories elsewhere in `data_package/` retain the earlier Qwen-only experiments. They have separate budgets, strategies and result definitions and should not be substituted for this matrix.
