# LLM Inference Systems — guided workbook

Learn from this repository's actual experiments. English technical terms are primary, with Chinese explanations for difficult concepts. For each lesson attempt the exercises before reading the solutions; after exams reproduce the experiment and make one controlled code change on a separate branch. The small randomly initialized decoder is a systems teaching model, not an instruction-following pretrained LLM. Teaching numbers are illustrative unless explicitly linked to recorded results.

## Lesson 1 — Causal attention, prefill and decode

**Concept.** Autoregressive generation predicts the next token conditioned on the prefix. Prefill processes the prompt; decode consumes previous generated tokens one at a time. In standard multi-head attention (MHA), Q,K,V are projections of the hidden representation. Attention uses softmax(QK^T/sqrt(d_head))V. A causal mask prevents a query from seeing future keys. Each layer has its own cache because its hidden representations differ.

中文：Prefill 并行处理输入序列，并给出第一个生成 token 的 logits；随后每轮 Decode 消耗上次输出。KV Cache 保存历史 K/V，不是保存所有历史 logits。

**Worked example.** B=2, T=3, width=8, H=2, head dimension=4. Projected QKV has shape [2,3,24], reshape [2,3,3,2,4] and permute to separate Q,K,V of shape [2,2,3,4]. Scores are [2,2,3,3]. For cached offset 3 and a two-token chunk, query absolute positions are 3,4, keys 0..4: first query permits keys 0..3, second permits 0..4. Scores are [2,2,2,5]. The returned output before LM head is [2,2,8].

**Source tour.** `inference/model.py:CausalAttention.forward` implements reshape, offset, cache append, mask and attention. `Block` uses pre-norm residual attention and MLP. `Decoder.forward` adds token/position embeddings, computes final normalization and logits. `decode` uses last-position logits and greedy argmax; there is no sampling or pretrained quality claim.

**Practice.** For B=1,T=4,width=16,H=4 and one new token after prefill, give Q/K/score shapes for the next cached forward. Why would a lower triangular mask constructed as if the new query were at position 0 be wrong?

**Reference answer.** Q=[1,4,1,4], cached K after append=[1,4,5,4], score=[1,4,1,5]. Query absolute position 4 can see all five keys. Treating it as position 0 would hide needed history. Run `python -m pytest -q tests/test_cache.py` and read chunked-logits equality tests.

## Lesson 2 — Dynamic vs static KV Cache

**Concept.** Without a cache, the decoder recomputes the full prefix per generation step. Dynamic KV cache retains history and appends K/V, avoiding redundant hidden-state computations but still attending to historical K/V. Static cache preallocates capacity and writes new entries to slices. It trades allocation/copy behavior for reserved memory. For standard MHA, logical KV bytes = 2 * L * B * T * width * bytes_per_element. In GQA/MQA use KV heads * head dimension instead of model width. Neither logical bytes nor reserved capacity is peak GPU memory.

**Worked example.** L=2, B=1, width=128, FP32, prompt P=32 and generated N=16. After emitting the last token but before consuming it, T=P+N-1=47. Bytes=2*2*1*47*128*4=96256=94 KiB. If static capacity=64, reserved bytes=131072=128 KiB. For B=1,L=32, KV heads=8, head dim=128, FP16,T=1024, bytes=2*32*1*1024*8*128*2=128 MiB.

**Source tour.** `inference/model.py:decode` selects full prefix vs last emitted ID. `inference/static_cache.py:StaticLayerCache.append` validates shape/dtype/device, copies only the new slice, updates length, and exposes used/allocated bytes. `decode_static` reserves exact consumed length by default. `tests/test_static_cache.py` checks greedy IDs, chunked logits, overflow and stable pointers. Numerical closeness of logits and equality of greedy IDs are different tests.

**Practice.** Why is P+N-1 not P+N? Will doubling context always double elapsed latency? Why may static allocation be slower for a short prompt?

**Reference answer.** The last emitted token is not yet a model input. Cache memory doubles for fixed dimensions, but runtime depends on prefill, attention, copies and hardware; not necessarily linear. Fixed allocation and slice management overhead can offset avoided concatenation. Run `python -m inference.static_benchmark --device cpu --lengths 128 512 1024 --steps 32 --repeats 5`. Recorded V0.2 static speedups 0.961x/1.015x/1.044x are mixed, not GPU results.

## Lesson 3 — Latency and fair experiments

**Concept.** TTFT (Time to First Token) is time until first generated token; TPOT (Time per Output Token after first) can be the mean interval (last-first)/(N-1). End-to-end latency includes prefill and decode. Throughput counts generated tokens across sequences divided by elapsed time. Local token callback time differs from network first-content time; synchronization and CPU transfers add instrumentation overhead. Greedy generation fixes sampling choices but can still be sensitive to numerical differences.

**Worked example.** One request produces four IDs at 10,14,19,25 ms and returns at 27 ms. TTFT=10 ms; mean post-first interval=(25-10)/3=5 ms; E2E=27 ms; throughput=4/0.027≈148.15 tokens/s. If only one output token is produced, the mean post-first interval is undefined, not zero. Comparing different model sizes or output counts is not a controlled cache comparison.

**Source tour.** `inference/benchmark.py:timed` uses synchronized stamps for each token; `inference/device.py` checks device and synchronizes accelerator. `inference/token_timing.py:TokenTimer` excludes prompt callback, requires one generated token per callback, validates callback IDs. `inference/hf_benchmark.py` is an optional pretrained-model path, not yet tested on real weights; do not claim otherwise. Look at `results/cpu_initial.json` and `docs/experiment_protocol.md`.

**Practice.** Compare a baseline taking 90 ms and optimized taking 60 ms on the same fixed generation. Compute speedup and percentage latency reduction. Why alternate experimental order and use warmups? Why cannot GPU times be measured simply by launching asynchronous operations and immediately stopping the CPU clock?

**Reference answer.** Speedup=1.5x; reduction=33.33%. Alternation reduces systematic time/order bias; warmups reduce startup effects. GPU launches are asynchronous; synchronize or use appropriate device events. Run `python -m pytest -q tests/test_token_timing.py` and `python -m inference.benchmark --device cpu --lengths 32 128 --steps 16 --repeats 5`.

## Lesson 4 — Iteration-level scheduling

**Concept.** Static admission waits for the entire active batch; continuous admission refills freed slots at the next logical round. In this implementation group keys are (cache offset, chunk length). Equal shapes share a real forward, different shapes require distinct forwards. A logical round is not a unit of time. Actual production engines use more advanced kernels/cache layouts; this is a shape-grouped baseline.

**Worked example.** Two slots; A arrives at tick 0 and needs 1 token, B arrives at 0 and needs 5, C arrives at 1 and needs 2. Tick 0 executes A/B; A finishes at time 1. Static admission waits until B finishes at 5, admits C at tick 5, finishes C at 7. Continuous admits C at tick 1, finishes C at 3 and B at 5. Slot utilization=8/(2*7)=57.1% static, 8/(2*5)=80% continuous. These are scheduling-slot, not GPU utilization metrics.

**Source tour.** `inference/scheduler.py:schedule` builds arrival and waiting deques, admits in order, groups states, packs cache, calls model, splits cache, frees completed requests. The benchmark checks every generated ID against independent decoding. `results/schedule_cpu.json` shows 4-slot rounds 28→14 but forward calls 36→46.

**Practice.** Two requests have cache offsets 10 and 12 and one-token chunks. Can current implementation batch them together in the same forward? If two schedules generate the same output with 14 and 28 rounds, is the former twice as fast?

**Reference answer.** No, the group keys differ. No, the number and cost of forwards, copies and prefill work differ. Run `python -m inference.schedule_benchmark` and compare forward calls, not only logical rounds.

## Lesson 5 — KV reservation and token budgets

**Concept.** KV reservation budget bounds worst-case consumed tokens of active requests. Input token budget bounds tokens entering model forwards in one logical round, including full new prompts and one input token for each continuing request. FCFS (First Come First Served) is strict: if the head request cannot fit, later requests wait even if smaller. This conservative policy avoids oversubscription under the logical model but may waste capacity (head-of-line blocking). No paged allocation or chunked prefill is implemented.

**Worked example.** Slots=3, KV budget=20, input budget=12. A requires prompt 6/output 5 → reserve 10. B requires prompt 7/output 2 → reserve 8. C requires prompt 2/output 2 → reserve 3. At tick 0, A fits; B cannot also fit the input budget (6+7=13), so C cannot bypass B. Next tick, A decode costs 1 input token, B fits (1+7=8), total reservation 18. C cannot fit KV (18+3=21). When B completes, release its reservation and reassess C.

**Source tour.** `inference/budget.py:schedule_budget`, `reserve`, admission loop, grouping and completion. Validate per-tick `reserved`, `input_tokens` and `active`. The precondition rejects requests that can never fit, preventing infinite wait. `tests/test_budget.py` exercises no bypass and release. Recorded `results/budget_cpu.json`: budget 64 vs 256 → 35 vs 14 rounds, 48 forwards each, medians 27.81 vs 29.23 ms.

**Practice.** With KV=16 and no active requests, a request reserves 18. Should it enter waiting? Would a shorter request behind an otherwise feasible but temporarily blocked head be admitted? What tradeoff might a bypass policy introduce?

**Reference answer.** Reject the impossible request early. Strict FCFS does not bypass. Bypass may raise utilization but starve large requests; define aging or fairness constraints, validate identical outputs, and report latency by request class. Run `python -m pytest -q tests/test_budget.py` and `python -m inference.budget_benchmark`.

## Lesson 6 — Profiling, singleton fast path and evidence

**Concept.** Performance optimization begins with a measured bottleneck. A singleton microbatch has one owner: the scheduler need not concatenate its past KV tensors or clone its returned batch slice. Multi-request batches still need pack/split in the current design; model attention still concatenates K/V internally. Manual phase timers are coarse; `torch.profiler` measures operator events, counts and CPU time. Self CPU time excludes child operators, whereas total includes them; summing nested total times double counts. Profile runs incur overhead, so time separate paired trials without the profiler and phase timers. The scheduler still counts logical copied bytes.

**Worked example.** L=2,width=64,FP32 → 1024 cache bytes/token. A singleton decoding with 10 cached tokens packs 10240 bytes and clones returned 11-token cache 11264 bytes = 21504 logical output bytes. The fast path saves those scheduler copies; it does not eliminate model operations. V0.7 recorded `aten::cat` 512→224, `aten::clone` 400→144 and `aten::copy_` 1040→784 for one profiled trial each. Seven separately timed repeats gave 46.25→40.23 ms (1.150x). The result is one toy CPU workload, not statistical proof or a GPU claim.

**Source tour.** `inference/budget.py` checks `singleton_fastpath`, `inference/profile_benchmark.py` collects phase timers, `inference/operator_benchmark.py` collects raw operator summaries and separate timings. `tests/test_profile.py` checks identical schedule/outputs, `tests/test_operator_benchmark.py` checks counts. Inspect `results/operators_cpu.json` and gzip. Note remaining cat calls: internal attention, token/output operations and other paths remain.

**Practice.** If the baseline takes 46.25 ms and the fast path 40.23 ms, compute percentage reduction. Can 56% fewer cat calls establish 56% less wall time? Why should unprofiled trials be independent? Propose a next experiment for heterogeneous loads.

**Reference answer.** About 13.0% lower latency. No; call cost varies and other operators dominate. Profiling changes execution overhead, so separate it from latency measurement. Sweep prompt/output lengths, arrival patterns, batch sizes and budgets, keep seeds and model fixed, record raw paired data, inspect cat/clone counts, variability, logical bytes and actual peak memory if supported. Run `python -m inference.operator_benchmark --repeats 7`.

## Lesson 7 — Research protocol and interview

**Research question.** Can we improve heterogeneous request scheduling without sacrificing correctness or exceeding memory budgets? Hypothesis: eliminating unnecessary copy operations benefits singleton-heavy workloads, not necessarily uniform ones. Prior V0.6 mixed/long workloads benefited, uniform did not; V0.7 provides operator-count evidence on long workload. This is a bounded engineering optimization, not a novel research contribution until literature and strong baselines establish novelty.

**Design exercise.** Plan chunked prefill: long prompt must be split into bounded chunks, partial prefill caches retain absolute positions, no generated token until final prefill chunk, decode budget competes fairly. Define invariant for input tokens, cache capacity and output equivalence; compare against current full prefill FCFS. Include impossible-request, partial-chunk and mixed-arrival tests. Measure actual wall time, not just rounds. Do not implement or claim verified until tests pass.

**Interview check.** (1) Why cache K/V not Q? (2) Why still read history? (3) Why is static cache not PagedAttention? (4) Why might more slots not improve real throughput? (5) How do you validate an optimization? Answers: (1) each decode needs new query and prior keys/values; old queries are not needed for next attention; (2) current query attends to historical keys/values; (3) fixed per-sequence storage differs from paged block management; (4) shapes/copies/compute/memory may dominate; (5) compare logits or outputs, invariants, controlled paired repeated trials, independent profiler evidence and report limitations.

**Exit checklist.** Hand calculate tensor shapes and KV bytes, reproduce tests, trace cache/scheduler source, independently implement one small tested improvement, read raw experimental results, distinguish logical from physical quantities and discuss actual pretrained/GPU limitations. Use honest portfolio claims. Future XPU/CUDA and production framework work remains a separate validation gate.

## Next practical lab (V0.8)

Continue with [the independent coding lab](practice_v080.md): work through the example, write your solution before reading the reference, run its tests, then try the extension.
