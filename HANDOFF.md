# Handoff — Inference Lab v0.8.0

Date: 2026-12-02. Independent repository https://github.com/yezhen0524/llm-inference-lab (main). Parent remote: 9f7b01e4eb4700446dd1a1895f92579a6b2dfde7. Verify latest head and exact CI before editing.

- V0.1–0.7: causal toy decoder, dynamic/static KV, continuous admission, token timing, FCFS budget, singleton fastpath and CPU operator profiles; seven-lesson workbook. Historical results preserved in STATUS.md/results/.
- V0.8: `inference/chunked_prefill.py`, `inference/chunked_benchmark.py`, `tests/test_chunked_prefill.py`. Decode-first allocation; strict FCFS full worst-case KV reservations, prompt may exceed token budget, no intermediate output. Actual grouped forwards. `results/chunked_cpu.json` and `.gz`: 2 workloads x 3 caps x 5 reps, all generated IDs equal independent decode. Long workload cap 4/16/32: 125.98/61.27/54.60 ms median, rounds 78/37/30, forwards 196/99/84. Timing is whole scheduler, logical arrivals, not physical request latency. No GPU or novelty claim.
- Learning: [index](docs/learning/README.md), workbook, [Lab 8](docs/learning/practice_v080.md) with hand calculation, two independent tasks, executed reference snippets and research challenge.
- Resume `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`; `python -m inference.chunked_benchmark --repeats 5`. Next: validate actual pinned pretrained model with compatible dependencies/weights when available, test realistic latency and precision, then XPU/CUDA and production engine comparison. Consider skipping intermediate logits or fair chunk admission only with tests and comparison. Transformers unavailable, no cached weights, Hugging Face DNS failed. No paid GPU, large downloads or laptop changes before Dec 20. Preserve separate repos; update handoff/archives and exact CI each round.

Local full regression: 34/34 passed. Remote CI must be checked for the exact latest commit.
