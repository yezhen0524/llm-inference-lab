# Mixed-row projection on CPU

The existing chunked scheduler skips the vocabulary head for a group containing only intermediate prefill. The opt-in select_mixed_rows flag also gathers just emitting sequences in a mixed group. The backbone and all KV cache rows continue through each layer. Greedy IDs map back to original request positions.

## Experiment
One CPU thread, random-weight 2-layer decoder, hidden width 64, four heads, batch slots 4, chunk cap 4, token budget 16, reservation budget 256. Twelve requests arrive together and each generates four tokens. Mixed prompt lengths repeat [8,17,8,17]; the uniform control uses 16 throughout. Use two warm-ups and 10 paired timing rounds per condition, alternating order. Head counts are collected outside timed trials. Both variants are checked against independent cached decoding and against each other's scheduling traces. A separate unit test selects discontiguous batch indices [1,3] with populated past, comparing the resulting logits and all KV entries.

| Vocab | Workload | Projected rows (old → new) | Baseline ms | Selected ms | Ratio of medians | Paired range |
|---:|---|---:|---:|---:|---:|---:|
| 64 | mixed | 53 → 48 | 19.29 | 19.41 | 0.994 | 0.834–1.114 |
| 64 | uniform | 48 → 48 | 9.72 | 9.73 | 0.999 | 0.792–1.057 |
| 4096 | mixed | 53 → 48 | 20.63 | 20.34 | 1.015 | 0.916–1.049 |
| 4096 | uniform | 48 → 48 | 10.84 | 10.80 | 1.004 | 0.951–1.133 |
| 16384 | mixed | 53 → 48 | 25.63 | 24.72 | 1.037 | 0.977–1.098 |
| 16384 | uniform | 48 → 48 | 13.37 | 13.90 | 0.962 | 0.860–1.172 |

The mixed workload saves five of 53 projected rows (9.4%). Runtime includes backbone work, grouping, index construction and output mapping. Ratios above one favour the candidate. Keep the existing default. These measurements cover the toy CPU configuration and provide a control for a future device experiment.

Reproduce from repository root with PYTHONPATH=. python experiments/mixed_head/bench.py results-local.json. Raw measurements appear in results.json.
