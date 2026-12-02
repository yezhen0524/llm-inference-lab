# Iteration-level scheduling

Static admission holds a batch until its longest request completes. Continuous admission refills freed slots at the next iteration. Example: two slots, A needs one token, B five tokens, C arrives at tick 1 and needs two tokens. Static finishes at tick 7; continuous at tick 5. Compute first-token and completion rounds for each request. These are logical rounds, not milliseconds.

In `schedule`, FCFS arrivals enter a queue; active requests are grouped by identical cache offset and chunk length so they can be processed together with the existing decoder. Different groups require separate forwards in the same logical round. Every cache is copied into per-request storage after the forward. This is intentionally a correctness baseline, not a paged/ragged GPU kernel; grouping and copying can erase the logical scheduling advantage. Compare actual token IDs against independent decoding.

Run `python -m inference.schedule_benchmark`. Eight requests with mixed lengths, two capacities and two policies. At capacity four, static takes 28 rounds and 36 forwards; continuous takes 14 rounds and 46 forwards. Discuss why fewer rounds do not establish lower wall-clock time. Next: measure wall time and memory, vary arrival rate and lengths, add token/memory budgets, and compare a real production scheduler. No claim of novelty or production speedup.
