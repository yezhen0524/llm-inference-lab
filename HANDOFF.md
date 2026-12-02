# Handoff — Inference Lab v0.8.0

Date: 2026-12-02. Independent repository https://github.com/yezhen0524/llm-inference-lab (main). Parent remote: 9f7b01e4eb4700446dd1a1895f92579a6b2dfde7. Verify latest head and exact CI before editing.

- V0.1–0.7: causal toy decoder, dynamic/static KV, continuous admission, token timing, FCFS budget, singleton fastpath and CPU operator profiles; seven-lesson workbook. Historical results preserved in STATUS.md/results/.
- V0.8: `inference/chunked_prefill.py`, `inference/chunked_benchmark.py`, `tests/test_chunked_prefill.py`. Decode-first allocation; strict FCFS full worst-case KV reservations, prompt may exceed token budget, no intermediate output. Actual grouped forwards. `results/chunked_cpu.json` and `.gz`: 2 workloads x 3 caps x 5 reps, all generated IDs equal independent decode. Long workload cap 4/16/32: 125.98/61.27/54.60 ms median, rounds 78/37/30, forwards 196/99/84. Timing is whole scheduler, logical arrivals, not physical request latency. No GPU or novelty claim.
- Learning: [index](docs/learning/README.md), workbook, [Lab 8](docs/learning/practice_v080.md) with hand calculation, two independent tasks, executed reference snippets and research challenge.
- Resume `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`; `python -m inference.chunked_benchmark --repeats 5`. Next: validate actual pinned pretrained model with compatible dependencies/weights when available, test realistic latency and precision, then XPU/CUDA and production engine comparison. Consider skipping intermediate logits or fair chunk admission only with tests and comparison. Transformers unavailable, no cached weights, Hugging Face DNS failed. No paid GPU, large downloads or laptop changes before Dec 20. Preserve separate repos; update handoff/archives and exact CI each round.

Local full regression: 34/34 passed. Remote CI must be checked for the exact latest commit.

## v0.9.0 checkpoint (supersedes earlier next steps)

Parent remote: `4c9c4f59bc93cdec36590072cff301fae4352047`. Verify current main and CI before editing. 39 local tests passed; run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q`, `python -m inference.logits_benchmark`. Read `docs/learning/practice_v090.md` and `results/logits_cpu.json`. Opt-in skip only when all members of a group are intermediate prefill; mixed groups still project all rows. Output and trace equality, count reductions and CPU paired timing verified; no actual pretrained/GPU speedup, no novelty claim. No Transformers, Docker or Hugging Face DNS in current container; do not claim real-model execution. Next: verify pinned pretrained weights and compatible engine when available; prepare reproducibility report and independent learning review; do not label v1.0 until relevant real-model gates pass. No laptop intervention before Dec 20 or paid GPU without approval. Keep separate repositories, save actual results, commit/CI, source archive and transfer index.

## Evidence review — 2026-12-02

Read `docs/research_report.md` (research report, literature, audit and Lab 10) before resuming. Code freeze parent `e88f230103c4211c062c9dc0217ed70189734ca2`; local 39/39 rerun and raw-data audit passed. Check exact latest remote CI; docs-only checkpoint, no v1.0 claim. Next: actual pretrained model and hardware validation, or independently study/reproduce after Dec 20. Do not invent benchmark results or incur paid compute. Keep separate repo and save portable migration index.
