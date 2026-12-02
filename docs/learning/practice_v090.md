# Lab 9 — Eliminate unused vocabulary projections

**Learning objective.** Identify computations required for the KV state versus computations needed to emit a token. Distinguish algorithmic operation counts from measured time, and defend a controlled optimization study. English terminology: vocabulary projection / LM head (词表投影), intermediate prefill (中间预填充), cache-only path (只更新缓存).

## Worked example

For decoder hidden width d=64 and vocabulary V=16384, the bias-free LM head maps one hidden row to V logits. The dense projection involves d*V = 1,048,576 multiply-accumulate operations for one row (approximately twice that many FLOPs if multiply and add are counted separately). If two equal-shape requests each process an intermediate chunk, neither emits yet, so the two output projections and argmax are unnecessary. Layer hidden states and each layer's K/V must still be computed. If one finishes its prompt and the other does not, this implementation projects both: it skips only when the entire group does not emit. It does not remove any attention, MLP or internal cache copies.

## Source tour

Trace `Decoder.forward(cache_only=True)` in `inference/model.py` and `schedule_chunked(..., skip_unused_logits=True)` in `inference/chunked_prefill.py`. Check the predicate: `prefill and seq.prefilled+n<len(seq.request.prompt)` for every group member. The strict inequality matters; equality means the first output token is needed. The default remains the reference path. Read `tests/test_logits_skip.py` for K/V equality, later logits, mixed group and independent decode checks. `inference/logits_benchmark.py` counts the head calls with a hook in separate runs; timed trials have no hook.

## Independent coding task

From `results/logits_cpu.json`, calculate the fraction of vocabulary projection rows eliminated and the reduction in median elapsed time. Explain why the two fractions differ. Confirm that each measured condition has the same number of logical rounds and equivalent output IDs/trace in the benchmark. Do not compare times across different vocabulary sizes as if they were paired model-identical measurements: weights change with vocabulary. Compare modes within each vocabulary.

### Reference answer (run from repository root)

```python
import json
from pathlib import Path
r = json.loads(Path('results/logits_cpu.json').read_text())
for s in r['summary']:
    before = s['baseline']['projected_rows']
    after = s['optimized']['projected_rows']
    print(s['vocab'], 'projection rows removed %', round(100*(before-after)/before,2),
          'time reduction %', round(100*(1-s['skip_ms']/s['baseline_ms']),2))
    assert before == 140 and after == 66
    assert len({x['rounds'] for x in r['rows'] if x['vocab']==s['vocab']}) == 1
assert r['correctness'] == 'output IDs and traces match'
```

Run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_logits_skip.py` and `python -m inference.logits_benchmark`. In a separate branch, deliberately replace the strict inequality with `<=`. Predict failure when the prompt ends, then run tests and revert. Design a stronger mixed-group test: one request has a final chunk and one still has remaining prompt. Check the first emitted token and later output IDs against independent decoding.

## Research capstone

Question: can selective projection of only emitting rows in mixed groups improve performance while preserving the original schedule? Define a baseline (all rows), current all-intermediate fast path, and proposed selective head. Keep model parameters, workload, device and generation fixed within each paired comparison. Verify cache equality, generated IDs and traces. Use separate count/profiler runs, warmup, alternating order and repeated uninstrumented timing. Record min/median/max and failures; vary mixed-group frequency, context and vocabulary. Compare theoretical operation reduction with actual timing and memory. A negative result is valid. Do not claim novelty or GPU speedup before literature comparison and real-model hardware evaluation.

## Interview practice and reference answers

**Why is the last-token LM head not needed for an intermediate chunk?** No output is emitted; future chunks consume cached layer K/V, not discarded logits. Final prefill and decode still need logits.

**Why might the optimization have little benefit?** Attention, MLP, Python overhead and cache copying still dominate. Small vocabulary makes the saved head comparatively cheap; mixed groups may need projections anyway.

**How do you prove correctness?** Check layer cache tensors and subsequent logits, compare greedy IDs to an independent baseline, and ensure the scheduler's trace and limits do not change. Mixed groups test the boundary case.

**What would change for a pretrained model?** Architecture, KV heads, dtype, tokenizer, kernels and numerical behavior can differ. The toy model is not a pretrained model; reproduce with pinned compatible weights and actual hardware before claiming deployment benefit.
