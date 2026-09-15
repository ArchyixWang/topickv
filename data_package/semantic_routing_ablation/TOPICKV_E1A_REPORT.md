# TopicKV E1a Semantic-Routing Ablation

Audit status: **PASS**

All deltas are paired `TopicKV - Key-only` LongBench scores. The overall confidence interval uses task-stratified bootstrap resampling with equal task weight.

| Task | n | TopicKV | Key-only | Paired delta | 95% CI | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| qasper | 20 | 0.463837 | 0.464472 | -0.000635 | [-0.011905, +0.010000] | 1/18/1 |
| 2wikimqa | 20 | 0.328571 | 0.295238 | +0.033333 | [+0.000000, +0.100000] | 1/19/0 |
| hotpotqa | 20 | 0.621310 | 0.621310 | +0.000000 | [+0.000000, +0.000000] | 0/20/0 |
| multifieldqa_en | 20 | 0.667625 | 0.667625 | +0.000000 | [+0.000000, +0.000000] | 0/20/0 |

| Macro mean | n | TopicKV | Key-only | Paired delta | Stratified 95% CI | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| 4-task macro | 80 | 0.520336 | 0.512161 | +0.008175 | [-0.002143, +0.025833] | 2/77/1 |
