# Does INT8 agreement change when the prompt is read in one pass?

A cached model normally reads the prompt in a single forward pass (prefill) and then processes one new token at a time (decode). The earlier experiment found that full-passage and sequential computations produced different INT8 predictions. Here, all three schedules reuse the cache. Only the length of the initial forward pass changes.

## Experiment

The experiment uses the same eight English passages, tokenizer IDs, two CPU threads, x86 quantization backend and SmolLM2-135M checkpoint as the [parent experiment](../README.md). FP32 and INT8 each receive the first 1, 8 or 16 observed tokens in one call. Both are then given the next observed token at each step, even if they predicted different tokens. The tied FP32 embedding and vocabulary head are preserved in both variants. The raw record contains every scored target's top prediction and negative log likelihood (natural log).

Target indices are zero-based. For prefill length P, target P is the first next-token prediction, taken from the last row of the prefill. Target P+1 is the first prediction after a cached single-token forward. Earlier targets are omitted. Rows in the archive start at target P, so index t-P identifies target t. The fresh one-token schedule controls for environment changes since the earlier experiment.

## Results

The newly measured one-token schedule reproduced all 324 previously archived top predictions and individual target losses for each precision. The other schedules are new executions against the same verified weights.

### At the prefill boundary

| Prompt tokens read at once | Positions | FP32/INT8 top-1 matches | One-token baseline on these exact targets |
|---:|---:|---:|---:|
| 8 | 8 | 4 | 5 |
| 16 | 8 | 4 | 7 |

Each row asks about the first prediction after prefill once per passage. The two rows score different target positions. Eight cases per row give a coarse diagnostic.

### Later in cached decode

For all three schedules, every target here follows at least one single-token decode call. Restricting to the same 196 observed targets (indices 17 through the end) removes differences in scored target sets.

| Prefill length | FP32/INT8 top-1 matches | Mean target NLL, FP32 | Mean target NLL, INT8 | INT8 matches its own one-token schedule |
|---:|---:|---:|---:|---:|
| 1 | 167/196 (85.2%) | 3.681 | 3.841 | 196/196 |
| 8 | 155/196 (79.1%) | 3.681 | 3.823 | 161/196 |
| 16 | 143/196 (73.0%) | 3.681 | 3.841 | 151/196 |

FP32 kept the same top prediction at every common position in all three schedules. For INT8, changing to a 16-token prefill changed its top prediction at 45 of 196 later positions, with both runs receiving identical observed tokens. The schedule effect persists into cached decode. Average target loss varies only slightly across these INT8 schedules, even as their top predictions change. Against the actual next token, FP32 scored 69/196 under every schedule, while INT8 scored 65/196, 65/196 and 64/196 respectively. Inter-model agreement measures sensitivity to precision and does not by itself establish downstream task accuracy.

These eight passages were reused to isolate the scheduling change. Their 196 positions are correlated within passages. This is a fixed-prefix, teacher-forced comparison; it measures neither free-running response quality nor latency. The experiment changes how prefill is computed and consequently which cached states enter decode. It does not isolate a particular layer, kernel or quantization scale as the cause. A deployment evaluation should reproduce its prompt processing schedule.

## Reproduction

From the repository root, in the same x86 CPU environment as the parent experiment (Python 3.12, PyTorch 2.8.0+cpu, Transformers 4.55.4):

    python experiments/smollm2_cpu/gate.py prepare snapshot
    python experiments/cpu_int8/prefill/measure_prefill.py snapshot /tmp/prefill-new.json
    python -I experiments/cpu_int8/prefill/analyze.py /tmp/prefill-new.json

To verify the checked-in summary without downloading the model or installing PyTorch:

    python -I experiments/cpu_int8/prefill/analyze.py
    python -m pytest -q experiments/cpu_int8/prefill/test_prefill_evidence.py
