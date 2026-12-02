# Static vs dynamic KV cache

## Understand

Dynamic KV cache appends new keys/values with concatenation, repeatedly allocating and copying old content. Static cache allocates fixed capacity once and copies only new keys/values into slices. Attention still reads history. The static views include only consumed tokens; the causal mask uses absolute positions.

## Hand calculation

For standard MHA, bytes = 2 * layers * batch * capacity * width * bytes_per_element. In this experiment: 2 * 2 * 1 * (128+32-1) * 128 * 4 = 325632 bytes. The last generated ID is not yet consumed. If capacity is 256, reserved storage is 524288 bytes, even though only 325632 bytes are logically used.

## Read and test

Trace `StaticLayerCache.append`, `CausalAttention.forward`, and `decode_static`. Test chunked logits against full recomputation; test overflow and stable buffer pointers. Why does static allocation not eliminate the attention computation? Why can a short-context static cache be slower?

## Experiment

Run `python -m inference.static_benchmark --device cpu --lengths 128 512 1024 --steps 32 --repeats 5`. Compare median total time and decode-only time separately. Allocation is counted in TTFT. The current CPU result is mixed; avoid claiming statistical significance. Later repeat on XPU/CUDA with wider models, batch sizes and controlled memory capacity. Logical tensor bytes are not peak allocation.
