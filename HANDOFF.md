# Handoff — Inference Lab v0.4.0

Date: 2026-12-02. Independent repository: https://github.com/yezhen0524/llm-inference-lab (main). Previous verified remote head: c95bf654f890750475b1432dcdbd760f54ed1747. Read latest remote head, README and STATUS before continuing; never overwrite unrelated user changes. This document does not embed its own commit hash.

## Evidence and scope
- V0.1–0.3: random-weight Transformer, dynamic/static KV cache, paired CPU experiments and actual toy-decoder iteration-level scheduling. V0.3 CI passed. At 4 slots continuous admission takes 14 vs 28 logical rounds but 46 vs 36 forwards; not a measured acceleration.
- V0.4: inference/token_timing.py instruments batch-one greedy generation callbacks; inference/hf_benchmark.py uses it, supports revision pinning, requires safetensors and defaults to local-only. tests/test_token_timing.py adds three tests using actual toy-decoder forwards plus error cases. Local Linux CPU suite 20 passed; HF script syntax checked.
- No Transformers package or pretrained weights available in this container. Real HF execution, XPU/CUDA, memory peaks and vLLM/SGLang not verified. Callback timing includes synchronization/transfer overhead. No research novelty or GPU speedup claim. CI status must be checked for exact latest commit.

## Resume
1. Check main head, Actions and tests: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q (Linux); use existing pytorch_xpu on Windows after 2026-12-20. Do not reinstall accelerator PyTorch blindly.
2. Reproduce earlier experiments: python -m inference.static_benchmark --device cpu; python -m inference.schedule_benchmark. For pretrained test once dependencies/weights are available: python -m inference.hf_benchmark --model <local-model-directory> --device cpu --lengths 32 128 --steps 16. Pin revision for downloads, record metadata, compare cached/uncached IDs; no downloads by default.
3. V0.5: token/memory-budget scheduling and actual timing of heterogeneous workloads, then XPU/CUDA profiling once hardware is available. Real pretrained verification remains a gate for v1.0; do not claim success merely from stub tests. No paid GPU without approval.
4. Keep separate from llm-serving-lab. Each version: update HANDOFF.md/STATUS.md, tests and raw data; record exact commit and CI evidence in portable checkpoint. No background execution between chats.
