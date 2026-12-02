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
