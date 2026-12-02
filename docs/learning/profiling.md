# CPU phase profiling and singleton microbatches

A singleton group has no other sequence to concatenate or split. The fast path passes its own input/cache directly and retains the returned cache. For groups larger than one, continue to pack and clone each slice to avoid retaining a finished request's batch storage. Internal attention still concatenates K/V; this is not zero-copy inference.

For FP32 width 64, two layers, MHA, each consumed token's logical cache is 1024 bytes. At cache length 10 before decoding and 11 afterward, the baseline scheduler copies 10*1024 + 11*1024 bytes for pack/unpack, excluding token tensors and the model's internal operations. The singleton fast path removes those two scheduler copies. These are tensor output bytes, not measured memory traffic or allocator peaks.

Run `python -m inference.profile_benchmark`. Same model, prompts, schedule and outputs across modes; 5 paired repeats with 2 warmups, alternating order. Manual phase timers include instrumentation and byte counting; phase medians need not sum to total median. Uniform workload has no singleton groups, so no expected copy reduction. Mixed and long workloads benefit in this toy CPU experiment. Compare raw rows and ask why this does not establish a production or GPU speedup. Later use operator profiling, separate uninstrumented timing, realistic workloads and actual pretrained models.
