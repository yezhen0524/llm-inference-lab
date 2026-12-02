# LLM Inference Lab

Controlled experiments in autoregressive decoding and inference performance. Independent from any serving gateway repository. Status: v0.9.0, experimental CPU baseline, not a production inference engine.

## Research question

How does reusing attention keys and values affect autoregressive decoding latency as context length changes? What memory cost does it introduce, and when do memory movement and scheduling become bottlenecks?

## Quick start (existing Python / PyTorch environment)

```powershell
python -c "import torch; print(torch.__version__); print(torch.xpu.is_available() if hasattr(torch,'xpu') else False)"
python -m pytest -q
python -m inference.benchmark --device cpu --lengths 32 128 256 --steps 16 --repeats 5
```

Only install missing packages. Do not reinstall PyTorch over an existing XPU/CUDA build. The CPU test requires pytest; no weights or internet required. On Windows Intel Arc, activate your existing `pytorch_xpu` environment before using the explicit `--device xpu` command. On NVIDIA use `--device cuda`. Explicit unavailable accelerators raise an error instead of silently running on CPU.

```powershell
conda activate pytorch_xpu
python -m inference.benchmark --device xpu --lengths 32 128 256 --steps 16 --repeats 5 --out artifacts/xpu.json
```

Do not interpret the CPU timing as Intel Arc or RTX 4060 performance. XPU/CUDA runs are not yet verified.

## What is implemented

- A randomly initialized decoder: token/position embeddings, pre-norm causal self-attention, residual blocks and MLP, greedy decoding.
- Full-prefix recomputation versus per-layer dynamic KV cache with offset-aware causal masking.
- Exact paired output checks, logits tolerance tests, multi-token cache chunks, causality and cache memory checks.
- Synchronized wall-clock timing, first-token latency, decode interval, end-to-end throughput, median repeated experiments, environment metadata and raw rows.
- Optional `inference.hf_benchmark` for a pretrained local Hugging Face model. This adapter is **not executed in the current environment** (Transformers and weights are not installed). It is deliberately separated from the verified baseline.

## Verified baseline

See [results/cpu_initial.json](results/cpu_initial.json) for actual CPU measurements, raw paired runs and metadata. Two layers, width 128, four heads, batch 1, FP32, 16 generated tokens, five repeats, two warmups. All paired greedy outputs matched. The decoder uses random weights: the experiment measures system behavior, not language quality. See [protocol](docs/experiment_protocol.md) for precise metric definitions and limitations.

## Optional real model benchmark (after environment verification)

Install compatible Transformers in the intended environment only after checking dependencies; don't change the accelerator build blindly. Use an already downloaded small causal LM and its tokenizer, e.g. Qwen2.5-0.5B-Instruct. The script defaults to local files only and never executes remote model code. `--allow-download` is an explicit opt-in.

```powershell
python -m inference.hf_benchmark --model D:\Models\Qwen2.5-0.5B-Instruct --device xpu --dtype float32 --lengths 32 128 --steps 16 --out artifacts/hf_xpu.json
```

This path measures instrumented token callback and total generation latency; cached and uncached greedy outputs are compared. Any mismatch is recorded rather than hidden. Model-specific support and memory capacity must be checked first.

## v0.2.0: static KV cache

Run `python -m inference.static_benchmark --device cpu --out artifacts/static.json`. The same decoder compares dynamic concatenation with fixed preallocation; allocation is included in TTFT. Five paired repeats at each context length are saved in `results/static_cpu.json`. Static cache was slightly slower at 128 tokens and modestly faster at 1024 tokens in this CPU run. See `docs/learning/static_cache.md` for interpretation. 13 CPU tests pass; GPU verification remains pending.

## Roadmap

1. Reproduce the baseline on Windows XPU, save hardware and software versions, then compare CPU/CUDA under controlled configurations.
2. Validate real pretrained-model results and measure precision/quality tradeoffs; use isolated environments for quantization dependencies.
3. Evaluate vLLM / SGLang in supported environments, with fixed model revision, workload and output lengths; use framework-specific profiler data.
4. Identify a bottleneck (dynamic cache copy or scheduling), implement one bounded optimization, compare correctness, latency, throughput and peak memory, and publish a reproducible technical report. No claim of novelty until literature and baselines are checked.

References: [PyTorch XPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html), [Transformers generation](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation), [vLLM platform requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

## v0.3.0: iteration-level admission

`python -m inference.schedule_benchmark --out artifacts/schedule.json` runs actual toy-decoder forwards using FCFS static or continuous admission. Equal cache offsets/chunk lengths share a batch; unequal shapes use separate forwards. All output IDs match independent decoding. At capacity four, logical rounds fall from 28 to 14 but forward calls increase from 36 to 46. Logical rounds are not measured latency. 17 CPU tests; see `results/schedule_cpu.json` and `docs/learning/scheduling.md`.

The committed `results/schedule_cpu.json` is a readable summary; `results/schedule_cpu.json.gz` preserves every original row/trace losslessly. Reproduction commands write uncompressed full JSON.

## v0.4.0: instrumented real-model benchmark path

The optional `inference.hf_benchmark` now records batch-one generated-token callback timestamps, checks callback IDs against returned IDs, supports a pinned `--revision`, requires safetensors, and defaults to local-only model loading. Tests exercise actual toy-decoder forwards through a compatible streamer contract. Transformers and pretrained weights are absent in the current Linux environment: actual Hugging Face integration, XPU and CUDA remain unverified. Timing includes callback transfers and synchronization; it is not uninstrumented engine throughput. See [handoff](HANDOFF.md).

## v0.5.0: budget-aware scheduling

`python -m inference.budget_benchmark` runs a strict FCFS reservation baseline with caps on active slots, worst-case consumed KV tokens and input tokens per logical iteration. Real toy-decoder forwards; every generated ID agrees with independent decoding. Five paired repeats at 64/256 KV-token budgets (same 64 input-token budget, 4 slots): 35/14 logical rounds, 48/48 forwards, median wall time 27.81/29.23 ms. No speedup claim. `results/budget_cpu.json` summary and `results/budget_cpu.json.gz` full traces. 24 CPU tests passed. See `docs/learning/token_budget.md` and `HANDOFF.md`.

## v0.6.0: CPU phase profiling and singleton fast path

Run `python -m inference.profile_benchmark`. The opt-in fast path skips scheduler-side KV pack/split copies for singleton microbatches without changing admission, trace or output IDs. Five paired repeats across uniform, mixed and long workloads: 0.987x, 1.107x and 1.098x median instrumented speedups. Uniform has zero singleton groups; mixed/long have all singleton groups. See `results/profile_cpu.json` and lossless raw archive, `docs/learning/profiling.md`. 27 CPU tests passed. Manual phase timers, not torch.profiler or GPU profiling; copy bytes are logical scheduler tensor-copy output volume, not hardware traffic. Internal attention concatenation and GPU/real-model validation remain pending.

## v0.7.0: operator profiling and independent timing

`python -m inference.operator_benchmark --repeats 7` runs seven paired profiler-free trials (no phase timers; copy accounting retained), then separate PyTorch CPU operator profiles for the long workload. Actual median 46.25/40.23 ms, speedup 1.150x. aten::cat calls 512/224, aten::clone 400/144, aten::copy_ 1040/784; remaining internal operations are not eliminated. Results in `results/operators_cpu.json` and full gzip archive. 28 local tests passed. One random-weight CPU workload, no statistical or GPU claim. No Transformers/weights in the local environment.

Study [Learning roadmap](docs/learning/README.md) and [seven-lesson workbook](docs/learning/workbook.md): tensor shapes, KV memory, benchmarking, scheduling, profiling, research design and interview practice.

## v0.8.0: chunked prefill

`python -m inference.chunked_benchmark --repeats 5` evaluates decode-first budget allocation and prefill chunks with actual grouped forwards. Prompts can exceed the per-iteration token budget; full worst-case KV is reserved, intermediate prompt chunks emit nothing, and all greedy IDs match independent cached decoding. Two workloads, caps 4/16/32, 5 repetitions per cell. Long-workload median CPU wall time 125.98/61.27/54.60 ms; logical rounds 78/37/30, forward calls 196/99/84. Smaller chunks did not improve this workload. See `results/chunked_cpu.json` and lossless `.gz`, [independent lab](docs/learning/practice_v080.md). Budget priority is not measured physical per-request latency; no ragged/paged kernel, preemption, GPU or real-model claim. Transformers absent; Hugging Face DNS failed.

## v0.9.0: skip unused intermediate-prefill logits

`python -m inference.logits_benchmark` compares identical scheduling and greedy outputs with opt-in cache-only forwards for all-intermediate groups. 39 CPU tests passed. Head calls 126→64, projected rows 140→66, median paired speedups 1.023x/1.059x/1.190x at vocab 64/4096/16384. Separate counting runs; actual CPU toy model, no GPU/pretrained claim. See [Lab 9](docs/learning/practice_v090.md) and `results/logits_cpu.json`.

## Evidence review (v0.9.0 code freeze)

Read [the research report and independent Lab 10](docs/research_report.md): audited raw data, literature alignment, acceptance gates, and portfolio claims. No new runtime release or real-model claim.
