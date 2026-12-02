# Inference Lab — guided learning / 学习路线

Goal: independently explain and reproduce the decoder, cache mechanisms and scheduling experiments, then design a fair optimization study. English terminology with Chinese explanations. Learn in sequence: concept → worked example → source → practice → answer → code verification. No manual setup before Dec 20.

| Lesson | Topic | Companion material | Mastery target |
|---|---|---|---|
| 1 | Causal Transformer, prefill and decode | `inference/model.py` | tensor shapes and causal mask |
| 2 | Dynamic/static KV Cache | [static cache](static_cache.md) | cache memory formula and equivalence |
| 3 | Metrics and fair benchmarking | `inference/benchmark.py`, `inference/token_timing.py` | TTFT/TPOT and controls |
| 4 | Static vs continuous admission | [scheduling](scheduling.md) | logical schedule by hand |
| 5 | Token budgets and FCFS | [token budget](token_budget.md) | reservation and head-of-line blocking |
| 6 | Profiling and optimization | [profiling](profiling.md), `inference/operator_benchmark.py` | interpret operator calls and paired times |
| 7 | Research protocol and interview | `HANDOFF.md`, `docs/experiment_protocol.md` | defend evidence and limits |

Read [the workbook](workbook.md) for worked problems, solutions, source tours and hands-on tasks. Allow roughly 14–18 focused hours, at your own pace. All required exercises use the random-weight CPU decoder, not a pretrained model. Use the existing XPU environment only after exams and verify device support before changing dependencies.

## V0.8 independent coding lab

Read [the new practice lab](practice_v080.md) after the core workbook. It includes a worked hand calculation, two independent coding tasks, runnable reference solutions and an open challenge.

## V0.9 capstone and interview lab

Read [the new capstone](practice_v090.md) after the previous practical lab. It includes a worked calculation, independent coding task, verified reference snippet, controlled research/design exercise and interview questions with answers.

## Lab 10 — evidence review and research defense

Read [the research report, section 8](../research_report.md#8-independent-learning-lab-10--defend-the-evidence). Recompute paired timing ratios from raw data, defend the optimization and propose one controlled extension before making a resume claim.
