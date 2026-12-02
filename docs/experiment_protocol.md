# Experiment protocol

## Hypothesis and controls

Cache reuse avoids recomputing previous-token Q/K/V and intermediate representations during decode. It does not eliminate attention over past keys. KV storage grows linearly with consumed tokens for standard multi-head attention. Dynamic concatenation introduces copy overhead; a static or paged layout is a later experimental condition, not implemented here.

For paired runs hold the random model weights, seed, prompt IDs, batch, dtype, device and output length fixed. Alternate condition order, warm each condition, synchronize accelerator before and after each generated token, record raw data. Both paths project only last-position logits in the timed decode. Compare greedy token IDs for every pair; independent tests check full logits numerically. Timing includes Python dispatch and synchronization overhead; per-token sync deliberately serializes this latency measurement and is not a production throughput test. Single-thread CPU comparison is illustrative; do not generalize to GPU or real LLMs.

## Metrics

- First-token latency: local elapsed time from generation start until first token is computed; not network TTFT.
- Decode interval: first-token completion to last-token completion.
- Mean time per output token after first: decode interval / (new tokens per sequence - 1); a per-batch step metric, not per-request production TPOT for variable sequences.
- Throughput: total generated IDs / end-to-end time, including prefill.
- KV tensor bytes: sum of logical cache tensor sizes. For this decoder, 2 * layers * batch * consumed tokens * width * bytes per element. The last generated token is not yet consumed, so consumed tokens = prompt length + new tokens - 1. This is not peak allocated GPU memory or total model memory; concatenation, intermediates, allocator and weights are excluded.
- Report paired greedy equality and median across repeated trials. Avoid claiming statistically significant improvement from five samples. Future studies should include variability, memory peaks, hardware versions and larger repeat counts.

## Next experiment

Sweep context length and batch under memory constraints. Record errors/OOM rather than dropping failed configurations. Evaluate static preallocation versus dynamic concatenation as a potential next controlled change. If validated on a real model, compare output quality on a fixed evaluation dataset and include throughput under concurrent load. Use dedicated benchmark runs rather than shared services for measurements.

## Static-cache extension (v0.2)

`inference.static_benchmark` uses the same model, prompts, output length and alternating trial order. Static allocation occurs inside the timed interval, not before prefill. The capacity defaults to the exact number of consumed tokens, so final logical used and reserved tensor bytes coincide; a larger capacity reserves more than is used. Dynamic final tensor bytes do not capture transient copies or allocator peak; neither figure is peak device memory. Rows retain TTFT, decode and end-to-end times. Five repetitions are exploratory and do not establish significance.
