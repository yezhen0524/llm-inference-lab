# Checkpoint — 2026-12-02

- Verified: 8 CPU pytest cases, paired CPU benchmark (32/128/256 tokens, five repeats per condition), raw JSON recorded.
- Optional HF script: syntax checked only; dependency/model integration pending.
- Not verified: Windows laptop, Intel Arc B390, RTX 4060, pretrained model, vLLM/SGLang, GPU memory peaks or published research.
- No model weights, credentials or user datasets included. No changes to existing environments.
- Next manual step after exams: activate laptop XPU environment, run CPU tests, then explicit XPU benchmark. Keep raw JSON. Discuss real-model choice before downloads or paid GPU resources.

## v0.2.0 — verified on Linux CPU

- 13/13 tests; dynamic/static greedy equality for every benchmark pair; chunked logits and stable storage pointers verified.
- 30 timed runs, 128/512/1024 context tokens, 32 generated tokens, batch 1. Static vs dynamic median speedups: 0.961x, 1.0152x, 1.0437x.
- These are CPU measurements on a random-weight decoder, not proof of GPU or production speedup. XPU/CUDA and real pretrained models remain pending.

## v0.3.0 — Linux CPU

- 17/17 tests; eight heterogeneous requests compared with independent cached decoding, both policies and two capacities.
- Continuous versus static: capacity 2, 24 versus 35 logical rounds; capacity 4, 14 versus 28. Forward calls at capacity 4 increase from 36 to 46. No wall-clock speedup claim. Dynamic tensor copies and shape grouping are correctness-oriented, not paged KV or production continuous batching.
- Next: real model benchmarks, cost-aware scheduling, GPU and memory analysis. No GPU or model weights used.

## v0.4.0 — Linux CPU

- 20/20 pytest tests passed; new token-timing tests use actual toy-decoder forwards, validate prompt exclusion and callback/returned ID matching. Optional HF script syntax checked.
- Transformers and pretrained weights absent; actual pretrained benchmark and accelerator results pending. No new speedup claim.

## v0.5.0 — Linux CPU

- 24/24 pytest tests passed; budget bounds, no FCFS bypass, release and impossible request rejection tested. Actual paired toy-model computation: KV budget 64/256, 35/14 rounds, 48/48 forwards, peak reserved 62/133 tokens, median 27.81/29.23 ms. All output IDs match independent decoding. Logical arrivals, not physical per-request latency or allocated GPU memory.
- Real pretrained models, XPU/CUDA, chunked prefill, paged cache, production scheduler and GPU profiling still pending.

## v0.6.0 — Linux CPU

- 27/27 tests; singleton fast path preserves outputs and scheduling traces. 30 paired instrumented runs across three workloads: uniform 21.64/21.93 ms, mixed 29.56/26.69 ms, long 44.91/40.89 ms (baseline/fast path medians). Logical scheduler KV copy volume mixed 2553856 -> 0 bytes; long 11575296 -> 0. No claim of eliminating internal model cache copies, GPU speedup or statistical significance.
- Manual CPU phase timers measure packing, forward, unpacking and residual time; byte counting overhead included. Fast path is opt-in. Actual pretrained models, hardware profiling, GPU memory peaks and paged KV remain pending.

## v0.7.0 — Linux CPU

- 28/28 local pytest tests passed. Seven paired profiler-free long-workload trials (copy accounting retained), 46.25/40.23 ms median baseline/fast path, 1.150x. Separate actual torch.profiler CPU traces summarized by operator: aten::cat 512/224, clone 400/144, copy_ 1040/784. All outputs and traces matched. One profile per mode, no GPU or statistical significance claim. Full raw results in gzip.
- Seven-lesson learning workbook and roadmap added. Transformers/weights unavailable locally, real pretrained and accelerator validation pending; no paid compute or laptop changes.

## v0.8.0 — Linux CPU

- New `inference/chunked_prefill.py` decode-first budget allocation, strict FCFS full KV reservations and shape-grouped actual forwards. Six new tests verify output equality, over-budget prompts, no early emission, bounds, decode priority, grouped forwards and release.
- Thirty measured CPU trials across mixed/long workloads, 4/16/32 chunk caps, five repeats per cell; all output IDs equal independent cached decode. Long workload 125.98/61.27/54.60 ms, 78/37/30 logical rounds, 196/99/84 forwards. No claim that larger chunks always improve GPU latency. Intermediate logits still computed; dynamic KV, no paged cache or preemption.
- Learning Lab 8 includes hand example, independent correctness and trace-audit coding exercises with executed references.
- Transformers absent, no cached weights; Hugging Face DNS failed. Real pretrained model, XPU/CUDA, production engines remain unverified.

Local full regression: 34/34 passed. Remote CI must be checked for the exact latest commit.

## v0.9.0 — Linux CPU

- 39/39 pytest (existing profiler informational warning). Cache-only opt-in for all-intermediate groups; cache/output/trace equivalence and mixed emitting group verified. 30 paired measured runs, 5 repeats per mode/vocab; head counts collected separately, 126→64 calls and 140→66 rows. Median baseline/skip ms 79.49/77.70, 89.54/84.53, 115.73/97.29 for vocab 64/4096/16384. No pretrained or GPU result.
- Lab 9 includes source tour, tested reference and interview/research challenge. Real model, hardware and novelty verification pending.

## Evidence review — 2026-12-02 (v0.9.0 code freeze)

- Reran 39/39 local tests (existing profiler warning); independently reconciled 30 logits timing rows and 30 chunked scheduling traces. Research report and Lab 10 added in docs/research_report.md. No runtime code changed; pretrained/hardware gates pending.
