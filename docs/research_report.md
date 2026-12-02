# Research report — correctness-preserving inference scheduling and optimization

**Evidence freeze:** v0.9.0, commit `e88f230103c4211c062c9dc0217ed70189734ca2`, 2026-12-02. Local regression rerun: 39 passed, one existing PyTorch Profiler informational warning. [CI for the evidence freeze](https://github.com/yezhen0524/llm-inference-lab/actions/runs/46821029793). This is a systems study of a small random-weight Transformer on CPU, not a pretrained model or production inference engine evaluation.

## 1. Research question

How do batching, token/KV budgets, and avoidable tensor operations affect scheduler efficiency while preserving autoregressive outputs? Logical scheduling improvements are not sufficient evidence of lower elapsed time. The study first establishes reference decoding, then isolates individual optimizations and checks correctness before measuring performance.

## 2. Methods

The decoder implements causal attention and per-layer dynamic KV caches, plus an independent static-cache comparison. The scheduling prototypes use FCFS admission, worst-case consumed-token reservation and logical arrivals. Equal cache offsets and input lengths can share a microbatch. The chunked-prefill scheduler prioritizes continuing decode, then consumes the remaining token budget with prompt chunks. Intermediate chunks update KV without emitting tokens.

For V0.9, the optional cache-only forward skips final normalization and vocabulary projection only if every sequence in a microbatch is still within intermediate prefill. A mixed emitting/non-emitting group follows the ordinary forward. This is safe because the head does not feed back into the stored attention K/V. The optimization does not skip attention or transformer blocks. It assumes evaluation mode and the decoder's current architecture; it is not a general proof for every model.

Correctness checks compare greedy token IDs against independent cached decoding, check numerical cache/logit equivalence where applicable, and require identical paired scheduling traces. Measurements use the same model and workload within each comparison, fixed seeds, warmups, alternating order and repeated wall-clock trials. Operator counts are collected separately where noted. Logical rounds are not milliseconds or physical request latency. The KV reservation sum is not peak allocated device memory.

## 3. Evidence progression

| Experiment | Recorded result | Interpretation |
|---|---|---|
| Full recompute vs dynamic cache | Context 32/128/256: 2.15x/3.92x/5.54x CPU median speedup | Reusing historical representations is useful in this controlled model |
| Dynamic vs static cache | Context 128/512/1024: 0.961x/1.015x/1.044x | Preallocation did not consistently accelerate CPU |
| Static vs continuous admission, 4 slots | 28 vs 14 logical rounds; 36 vs 46 forward calls | Better slot utilization need not reduce actual work |
| KV budget 64 vs 256 | 35 vs 14 rounds; 48 vs 48 forwards; 27.81 vs 29.23 ms | Larger reservation capacity did not improve measured wall time |
| Singleton fast path, long workload | 46.25 vs 40.23 ms (separate profiler-free measurement, 7 paired repetitions) | Eliminating scheduler-level singleton copies improved this workload |
| Chunked prefill, long workload | Caps 4/16/32: 125.98/61.27/54.60 ms | Small chunks introduce extra forwards and overhead |

The singleton optimization's separate CPU operator profile reports aten::cat 512 to 224, aten::clone 400 to 144 and aten::copy_ 1040 to 784 calls. These counts do not measure memory-bus traffic. Dynamic concatenations internal to attention remain. Do not combine speedups from different experiments into one overall claim.

## 4. Cache-only prefill ablation

Same workload within each vocabulary condition; width 64, two layers, four heads, batch capacity four, KV budget 512, input token budget 32, chunk cap 8; two warmups and five measured paired repetitions per condition.

| Vocabulary | Ordinary median ms | Cache-only median ms | Ratio of medians | Individual paired speedup range |
|---:|---:|---:|---:|---:|
| 64 | 79.49 | 77.70 | 1.0230 | 0.9950–1.0355 |
| 4096 | 89.54 | 84.53 | 1.0593 | 1.0478–1.2048 |
| 16384 | 115.73 | 97.29 | 1.1896 | 1.1003–1.2107 |

Head invocations fell from 126 to 64 and projected rows from 140 to 66 (52.86% fewer rows); counts were collected outside the timed trials. The 16,384-vocabulary condition showed approximately 15.93% lower median elapsed time. Speedup is baseline median / optimized median; it is not the median of paired ratios. At vocabulary 64 one paired ratio is below one. This is exploratory evidence, not statistical significance or a universal acceleration claim. Vocabulary conditions use separately initialized model configurations; the causal comparison is within each condition.

## 5. Evidence audit and reproduction

On 2026-12-02 a separate recomputation checked all 30 saved logits timing rows, paired repeat IDs, median times, ratios and recorded projection counts. All 30 chunked-prefill raw traces were checked for slot/KV/input-token limits, forward and round counts, and equality of recorded generated IDs across conditions within each workload. The readable chunked summary matches its compressed counterpart. This audits consistency of saved results; it does not regenerate the original wall times or independently prove that every original run was executed as described. The full regression suite was rerun separately.

Evidence: [logits raw data](../results/logits_cpu.json), [chunked summary](../results/chunked_cpu.json), [chunked raw data](../results/chunked_cpu.json.gz), [operator profile](../results/operators_cpu.json), [operator raw data](../results/operators_cpu.json.gz).

From repository root, using an existing compatible PyTorch environment:
```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m inference.operator_benchmark --repeats 7 --out artifacts/operators.json
python -m inference.chunked_benchmark --repeats 5 --out artifacts/chunked.json
python -m inference.logits_benchmark --repeats 5 --out artifacts/logits.json
```

Record CPU/GPU model, software versions, model configuration, dtype, device, seeds and workload. Preserve all trials. For hardware measurements add synchronized latency, peak memory and operator-level evidence. For serving latency, use real arrivals, separate prefill and decode measurements and report per-request TTFT/TPOT, not logical ticks.

## 6. Literature alignment (selected foundational work)

- [Orca, Yu et al., OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu): iteration-level scheduling and selective batching motivate the distinction between request-level and iteration-level admission. This lab uses equal-shape groups and does not implement Orca's distributed engine.
- [PagedAttention/vLLM, Kwon et al., SOSP 2023](https://doi.org/10.1145/3600006.3613165): block-based KV management targets memory fragmentation and sharing. This lab's contiguous dynamic/static caches and reservation accounting are not a paged allocator or a reproduction of vLLM.
- [Sarathi-Serve, Agrawal et al., OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal): chunked prefill reduces interference with decode under a throughput/latency objective. This lab implements a simpler decode-first scheduler, not Sarathi's stall-free GPU scheduling or pipeline-parallel optimization.
- [DistServe, Zhong et al., OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin): separates prefill and decode GPU resources for SLO-constrained goodput. This lab does not disaggregate GPUs.

These are scoped reading notes from official publication abstracts, not a systematic literature survey or reproduced paper results. Avoid claiming novelty for skipping unused logits: it is a correctness-preserving implementation optimization whose relationship to existing engines needs source-level review.

## 7. Remaining research and portfolio gates

Transformers and pretrained weights are unavailable in the current environment; Hugging Face DNS lookup failed. XPU/CUDA, actual pretrained generation, memory-peak profiling, production frameworks and real physical TTFT/TPOT remain unverified. A useful next experiment fixes a pinned pretrained model revision, compares correct token IDs with a reference, then measures multiple prompt and output distributions on the same hardware. Inspect engine code for existing selective logits behavior before proposing a new method. No new paid GPU resources or laptop operations before Dec 20.

A defensible resume bullet, after personally reproducing and explaining the project: "Implemented and evaluated a CPU Transformer inference prototype with KV caching, iteration-level admission, token budgets and chunked prefill; profiled avoidable KV copies and reduced vocabulary-projection rows by 52.9% in a controlled cache-only ablation." Explain the AI-assisted implementation and your own verification or extensions; do not claim independent research authorship, GPU acceleration or production impact before those are demonstrated.

## 8. Independent learning lab 10 — defend the evidence

Read `inference/chunked_prefill.py`, `inference/model.py` and `inference/logits_benchmark.py` first.

**Worked example.** Suppose a 64-wide hidden state projects to 16,384 logits. A dense head uses 64 x 16,384 multiply-accumulates per row. Removing 74 projected rows removes 77,594,624 multiply-accumulates in this idealized count. That is not equivalent to measured end-to-end FLOPs saved, since the rest of the model and memory operations remain. A 1.19x speedup corresponds to about 15.9% lower time, not 19% lower time.

**Independent coding task.** Recalculate all three paired ratios and their min/max from raw rows. Check both modes use the same five repeat IDs. Then write a test that deliberately includes a microbatch with one intermediate prefill and one emitting sequence. Explain why skipping the whole head would be wrong. Do not alter the evidence freeze or claim completion before running your own test.

**Reference core** (run at repo root):
```python
import json, statistics, math
with open("results/logits_cpu.json") as f:
    data = json.load(f)
for s in data["summary"]:
    v = s["vocab"]
    a, b = [{r["repeat"]: r["seconds"] for r in data["rows"]
             if r["vocab"] == v and r["skip_unused_logits"] == skip}
            for skip in (False, True)]
    assert a.keys() == b.keys() == set(range(5))
    ratio = statistics.median(a.values()) / statistics.median(b.values())
    assert math.isclose(ratio, s["speedup"])
    paired = [a[k] / b[k] for k in a]
    print(v, ratio, min(paired), max(paired))
```
The corresponding calculation was executed as part of the evidence audit.

**Interview prompts with answers.** Why does fewer scheduler rounds not imply lower latency? Unequal shapes lead to separate forwards and copy overhead. Why does static cache need a capacity estimate? It trades allocation/copy work for reserved space. Can the head be skipped during the final prompt chunk? No: its logits determine the first output token. Is the measured copy count GPU bandwidth? No: it counts operations or logical tensor output volume.

**Research extension.** Test the hypothesis that selective projection of only emitting rows helps mixed groups. Establish an identical-output baseline, inspect existing implementations first, separate compute counts from timing, and report a negative result if present. This is a proposed independent task, not a completed experiment.
