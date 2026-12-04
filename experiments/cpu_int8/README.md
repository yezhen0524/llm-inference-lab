# SmolLM2-135M: CPU dynamic INT8 versus FP32

Can a CPU decoder use less storage and return sooner while preserving the original model's outputs? This experiment measures the three outcomes separately on a fixed checkpoint. It quantizes the 210 linear layers in the Llama decoder body with PyTorch dynamic qint8, using the x86 backend. The token embedding and the tied vocabulary head share their original FP32 weight. Normalization, residual and KV tensors remain floating point. The source checkpoint is BF16 and both variants start from the same FP32-loaded weights.

## Latency and storage

Batch size one, eager attention, KV caching, two intra-op threads and one inter-op thread on an AMD EPYC 9V74 CPU. There are two independent sample texts and two nested prefix lengths per text (four test inputs). Each variant receives one untimed warm-up per input. Four timed pairs then alternate FP32-first and INT8-first. Timing starts with an already tokenized input, includes the greedy generation call and materializing the eight IDs, and excludes model loading, packing, warm-up, tokenization and HTTP. Greedy generation suppresses premature termination to deliver exactly eight IDs every time.

| Input | Prompt tokens | FP32 median, ms | INT8 median, ms | Median paired FP32/INT8 | Paired range |
|---|---:|---:|---:|---:|---:|
| Bakery | 16 | 582.64 | 308.12 | 1.914 | 1.780–2.017 |
| Bakery | 40 | 579.03 | 296.73 | 1.952 | 1.787–2.092 |
| Paper bridge | 16 | 548.78 | 301.11 | 1.866 | 1.729–1.942 |
| Paper bridge | 40 | 610.95 | 296.05 | 2.004 | 1.805–2.264 |

Serializing each model with torch.save(model.state_dict()) produced 538,149,619 bytes for FP32 and 219,806,563 bytes for INT8 (59.16% smaller). This counts the floating-point tensors, packed decoder weights and serialization overhead. Peak RSS, deployed archive size and KV memory consumption require separate measurements.

## Output fidelity

The eight original English passages in samples.json supply 324 scored next tokens. Both implementations see the same observed tokens, even after they predict different tokens. Mean target negative log likelihood (NLL) is weighted by token count and uses natural logarithms. A higher NLL assigns lower average log probability to those observed words. Inter-model top-1 agreement counts shared argmax IDs, irrespective of whether the argmax equals the observed next token.

| How the same known prefixes were scored | FP32/INT8 top-1 matches | FP32 target NLL | INT8 target NLL |
|---|---:|---:|---:|
| One full causal forward per passage | 157/324 (48.5%) | 4.0142 | 4.9524 |
| One observed token per forward with growing KV cache | 253/324 (78.1%) | 4.0142 | 4.3386 |

The FP32 argmax agreed across scoring modes at all 324 positions. INT8 agreed with itself across modes at only 161/324. Dynamic activation quantization can change its scales when forward-call shapes and activation groups change. This comparison varies both token grouping and cache use; it does not isolate a causal mechanism. In the single-token cached run FP32 chose the observed target 97 times, versus 93 for INT8. Real generation includes an initial multi-token prefill before decode; the four timed generate calls per variant-input directly test that path. The probe supports a latency/storage tradeoff, and provides a reason to run representative quality tests before enabling the faster path by default.

First generated IDs disagreed on all four generation inputs. Repeated timing rounds reproduce identical output IDs within each variant; there are four generation comparisons, not sixteen independent examples. Target-token likelihood, agreement with FP32 and exact continuation identity answer different questions. Eight short English passages cannot establish downstream task accuracy.

## Reproduce

Use an isolated x86 Linux CPU environment with Python 3.12, PyTorch 2.8.0+cpu and Transformers 4.55.4. The eager dynamic quantization API is the one shipped in this pinned PyTorch release. Inputs, per-position target NLLs and greedy IDs are included for standard-library verification. From the repository root:

    python experiments/smollm2_cpu/gate.py prepare snapshot
    python experiments/cpu_int8/measure.py snapshot /tmp/int8-new.json
    python experiments/cpu_int8/incremental.py snapshot /tmp/step-new.json --raw /tmp/int8-new.json
    python -I experiments/cpu_int8/analyze.py /tmp/int8-new.json /tmp/step-new.json

To verify the checked-in evidence without a model download:

    python -I experiments/cpu_int8/analyze.py
    python -m pytest -q experiments/cpu_int8/test_quant_evidence.py
