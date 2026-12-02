# Lab 8 — Chunked prefill / 分块预填充

**Learning objective:** implement and verify an iteration scheduler that supports prompts longer than one token budget. Work in a separate branch after exams. All required experiments use the local randomly initialized decoder and CPU; no pretrained weights are needed.

## 1. Concept

Prefill consumes the prompt, producing the logits for the first generated token at the final prompt position. Decode consumes a previously generated token, appends its K/V and generates the next token. A chunked prefill splits a prompt into sequential pieces; the previous chunk's cache supplies context and absolute positions. Causal attention must see the earlier keys and only the allowed keys of the current chunk. Intermediate prompt chunks **must not** emit output tokens. （未读完整 prompt 时，不能提前采样作为输出。）

The V0.5 `schedule_budget` rejects a prompt longer than its full-prompt budget. V0.8 `schedule_chunked` instead reserves its entire worst-case KV length at admission, gives decode requests one token of budget each, then assigns at most `chunk_cap` tokens per prefill in admission order. This is a conservative strict-FCFS educational policy, not vLLM's scheduler. Decode priority applies to budget allocation, not GPU overlap or measured per-request latency. Equal cache offsets/chunk lengths share actual forwards; distinct shapes split into microbatches.

## 2. Hand calculation with worked solution

Two slots, token budget 4, chunk cap 4, KV reservation budget 16. A arrives at tick 0, prompt length 1, output length 4. B arrives at tick 1, prompt length 9, output length 1. Reserve A=1+4-1=4, B=9+1-1=9, total 13. Plan every round.

| Tick | A input | B input | Tokens charged | Output emitted |
|---|---:|---:|---:|---|
| 0 | prefill 1 | — | 1 | A1 |
| 1 | decode 1 | prefill 3 | 4 | A2 |
| 2 | decode 1 | prefill 3 | 4 | A3 |
| 3 | decode 1 | prefill 3 | 4 | A4 and B1 |

**Solution:** B's first token completes at tick boundary 4; relative to arrival 1, its logical first-token delay is 3 rounds. Both requests finish at boundary 4. Cache consumption excludes each last emitted token. If `chunk_cap=2`, B's 9 tokens require 5 prefill rounds and complete at boundary 6; A still completes at boundary 4. Logical ticks do not represent milliseconds.

## 3. Source tour

- `inference/chunked_prefill.py::Sequence`: per-request cursor, cache, emitted IDs.
- `schedule_chunked`: admission/reservation, decode-first plan, shape groups, actual forwards, output emission and reservation release.
- `inference/model.py::CausalAttention.forward`: causal mask with past length offset.
- `tests/test_chunked_prefill.py`: correctness vs independent decode, budget constraints, partial prompt, decode priority and group tests.
- `inference/chunked_benchmark.py`: two workloads, caps 4/16/32, warmups and five measured runs per cell; full traces in `results/chunked_cpu.json.gz`.

## 4. Coding task A — independent correctness test

Construct a prompt longer than the per-iteration budget. Compare output to independent cached decoding, check each prefill chunk size, and ensure the first output is not emitted before prefill completes. Modify the prompt length and chunk cap; predict and verify the number of logical rounds.

**Reference solution:**

```python
import torch
from inference.model import Config, Decoder, decode
from inference.scheduler import Request
from inference.chunked_prefill import schedule_chunked
torch.set_num_threads(1); torch.manual_seed(8)
m = Decoder(Config(vocab=32,width=16,heads=4,layers=2,max_seq=64)).eval()
r = Request('long',0,tuple(range(11)),3)
a = schedule_chunked(m,[r],1,32,4,3)
b = decode(m,torch.tensor([r.prompt]),r.steps,True)[0][0].tolist()
assert a['requests'][0]['output'] == b
assert a['requests'][0]['first_tick'] == 4
assert a['finish_tick'] == 6
for t in a['trace']:
    assert t['input_tokens'] <= 4
    for e in t['events']:
        if e['phase'] == 'prefill' and e['prefilled'] < len(r.prompt):
            assert e['emitted'] == 0
```

## 5. Coding task B — independent trace audit

Audit every recorded trial from the gzip archive: test token and KV bounds, unique per-tick event IDs, and no emission before full prompt. Use the workload's prompt lengths rather than reading expected output lengths from the trace itself.

**Reference solution:**

```python
import gzip, json
from pathlib import Path
r = json.loads(gzip.decompress(Path('results/chunked_cpu.json.gz').read_bytes()))
for row in r['rows']:
    specs = r['workloads'][row['workload']]
    for t in row['trace']:
        assert t['reserved'] <= r['kv_budget']
        assert sum(e['input_tokens'] for e in t['events']) == t['input_tokens'] <= r['token_budget']
        assert len({e['id'] for e in t['events']}) == len(t['events'])
        for e in t['events']:
            if e['phase'] == 'prefill':
                assert e['input_tokens'] <= row['chunk_cap']
                assert e['emitted'] == int(e['prefilled'] == specs[int(e['id'])][0])
    for q in row['requests']:
        assert len(q['output']) == specs[int(q['id'])][1]
```

## 6. Interpret the experiment and design a follow-up

Long workload median times (4/16/32 token cap) = 125.98/61.27/54.60 ms; logical rounds 78/37/30, forward calls 196/99/84. A smaller cap caused more forwards and intermediate work here. All output IDs match independent cached decoding. The result is not proof that larger chunks always reduce latency; real GPU prefill/decode interference, ragged batching, arrivals and SLOs change the tradeoff. The current model also computes final-position logits for intermediate chunks, an additional possible overhead, and uses dynamic KV rather than paged storage.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_chunked_prefill.py
python -m inference.chunked_benchmark --repeats 5
```

Challenge (not pre-solved): hold model, workload, token budget, seed and output lengths fixed; vary chunk cap, measure actual independent wall time and logical delay separately. Then design a second workload with long prompts plus short decoding requests. Explain starvation risk for strict FCFS, and propose a fair scheduling policy without claiming it is implemented. Before GPU experiments, confirm backend support and use realistic workloads and actual first-token timestamps.
