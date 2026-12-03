# TopicKV data package

The current three-model results are documented in [ispa2026/README.md](ispa2026/README.md). That directory contains 1,440 compact numerical run records, task and model summaries, and the GQA counting ablation.

The experiments below are preserved from the earlier Qwen-only artifact. Their table/figure numbers and selection-budget notation refer to that version.

# Earlier Qwen-only data artifacts

## 1. Manuscript-to-file map

| Manuscript item | Primary data file | Notes |
|---|---|---|
| Table 2 and Fig. 3(a-b) | `paper_results/main_results_b4.csv` | Five methods at the frozen per-head budget B=4 |
| Fig. 3(c) and the abstract's Qasper B=2 result | `budget_sweep_224_runs/tables/b_sweep_aggregate.csv` | Qasper points at B in {1,2,4,8,16,32}; also contains MMLU and GSM8K checks |
| Paired budget-sweep statistics | `budget_sweep_224_runs/tables/b_sweep_paired.csv` | Paired deltas, bootstrap intervals, and win/tie/loss counts |
| Budget and matrix audit | `budget_sweep_224_runs/tables/b_sweep_audit.json` | Expected status: PASS |
| Run-level budget data | `budget_sweep_224_runs/per_run/all_224_runs.csv` | One row per GPU run |
| Fixed budget-sweep inputs | `budget_sweep_224_runs/inputs/unique_16_inputs.csv` | Four Qasper, eight MMLU, and four GSM8K inputs |
| Table 3 semantic-routing ablation | `semantic_routing_ablation/topickv_e1a_task_results.csv` and `.json` | TopicKV versus key/radius-only routing on four LongBench tasks |
| Ablation macro result | `semantic_routing_ablation/topickv_e1a_overall.csv` and `.json` | Task-stratified paired bootstrap summary |
| Ablation per-prompt scores | `semantic_routing_ablation/<task>/public_summary.json` and sample directories | 20 fixed prompts per task and two routing strategies |

## 2. Metric definitions

- `B` / `top_k_per_head`: the final number of CPU-resident keys selected for
  each query head before grouped-query-attention (GQA) union.
- `selected_refs`: the accumulated per-query-head selections before GQA union.
- `retrieved_refs` or `cpu_kv_rows`: post-GQA CPU-resident KV-row accesses
  accumulated across layer-step calls. This count is not PCIe bytes, bandwidth,
  a count of globally unique prompt tokens, or a latency measurement.
- `candidate_refs`: candidates produced before exact final reranking.
- `retrieval_seconds`: CUDA-synchronized time attributed to the retrieval phase
  in that experiment. Timing is hardware and environment dependent.
- `score_percent`: the task score multiplied by 100.
- `macro_f1`: the equal-weight mean across Qasper, 2WikiMQA, HotpotQA, and
  MultiFieldQA-en in the manuscript's four-task comparison.

## 3. Main B=4 source table

`paper_results/main_results_b4.csv` is the compact figure/table input assembled
from the frozen experiments. Its columns are:

- per-task F1 percentages for the four LongBench tasks;
- equal-weight `macro_f1`;
- post-GQA `cpu_kv_rows`;
- comparable `retrieval_seconds` where available.

Blank values mean that the measurement is not applicable or was not produced by
the comparable experiment. In particular, Full Attention keeps the complete KV
cache in GPU memory and therefore has no CPU-offload-path row count.

## 4. Budget sweep

The compact sweep contains 224 completed GPU runs:

| Benchmark | Full Attention | Naive Offload | MagicPIG | TopicKV | Total |
|---|---:|---:|---:|---:|---:|
| Qasper | 4 | 4 | 24 | 24 | 56 |
| MMLU | 8 | 8 | 48 | 48 | 112 |
| GSM8K | 4 | 4 | 24 | 24 | 56 |
| Total | 16 | 16 | 96 | 96 | 224 |

The manuscript uses Qasper as the long-context evidence. MMLU and GSM8K are
small-sample capability checks and should not be presented as long-context gains.
MagicPIG is a reimplementation, not an official implementation result.

## 5. Semantic-routing ablation

The ablation compares semantic-centered routing (`topic_kv`) with key/radius-only
routing (`key_only`) while fixing the balanced topology, B=4, candidate budget
C=16, topic/global split, scan fraction, and radius penalty. It contains 20 paired
prompts from each of Qasper, 2WikiMQA, HotpotQA, and MultiFieldQA-en.

Important completeness note:

- all 160 generated texts, public scores, run metadata, and summaries are present;
- `retrieval_trace.jsonl` and `topic_trace.jsonl` are absent from this compact pull;
- consequently, `semantic_routing_ablation/audit.topickv_e1a.json` reports `FAIL`
  for missing trace artifacts even though the score/summary matrix is complete;
- do not describe this local copy as a trace-complete raw archive.

## 6. External sources and privacy

The evaluation uses public benchmark material, including THUDM/LongBench. This
package does not contain private participant data. Users remain responsible for
the licenses and terms of the original datasets and model checkpoint.

For provenance, copied run metadata uses identity-neutral placeholder paths.
These paths contain no credentials and are not runtime dependencies.
