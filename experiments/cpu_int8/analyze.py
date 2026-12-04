"""Recompute the archived teacher-forced and paired generation metrics (standard library)."""
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent


def summarize(raw):
    keys = ("fp32", "int8")
    nll = {k: [] for k in keys}
    same = total = 0
    assert [r["passage"] for r in raw["quality"]] == list(range(8))
    for row in raw["quality"]:
        n = len(row["input_ids"]) - 1
        total += n
        for key in keys:
            assert len(row[key]["nll"]) == len(row[key]["top1"]) == n
            assert all(math.isfinite(x) and x >= 0 for x in row[key]["nll"])
            nll[key].extend(row[key]["nll"])
        same += sum(a == b for a,b in zip(row["fp32"]["top1"], row["int8"]["top1"]))
    means = {k: sum(nll[k])/total for k in keys}
    first = identical = 0
    latency = []
    for passage in range(2):
        for context in (16, 40):
            rows = [r for r in raw["timing"] if (r["passage"], r["context"]) == (passage,context)]
            assert [r["pair"] for r in rows] == list(range(4))
            for i, row in enumerate(rows):
                assert row["order"] == (list(keys) if i % 2 == 0 else list(keys[::-1]))
            for k in keys:
                assert all(len(r[k]["ids"]) == raw["steps"] and r[k]["seconds"] > 0 for r in rows)
                assert all(r[k]["ids"] == rows[0][k]["ids"] for r in rows)
            a, b = [rows[0][k]["ids"] for k in keys]
            first += a[0] == b[0]
            identical += a == b
            ratios = [r["fp32"]["seconds"]/r["int8"]["seconds"] for r in rows]
            latency.append({"passage":passage,"context":context,
                            "fp32_median_ms":round(1000*median(r["fp32"]["seconds"] for r in rows),3),
                            "int8_median_ms":round(1000*median(r["int8"]["seconds"] for r in rows),3),
                            "paired_speedup_median":round(median(ratios),3),
                            "paired_speedup_range":[round(min(ratios),3),round(max(ratios),3)]})
    assert len(raw["timing"]) == 16
    size_ratio = raw["sizes"]["int8"]["state_dict_bytes"] / raw["sizes"]["fp32"]["state_dict_bytes"]
    return {"quality_positions":total,"top1_matches":same,"top1_fraction":same/total,
            "mean_target_nll_nats":means,"int8_minus_fp32_nll_nats":means["int8"]-means["fp32"],
            "unique_generation_inputs":4,"matching_first_ids":first,"identical_continuations":identical,
            "int8_fraction_of_fp32_state_dict_bytes":size_ratio,"latency":latency}


def score_cache(ref, inc):
    assert inc["snapshot"] == ref["snapshot"] and inc["torch"] == ref["versions"]["torch"]
    assert len(inc["quality"]) == len(ref["quality"]) == 8
    groups = {"fp32": [], "int8": []}
    mode_matches = {k: 0 for k in groups}
    target_hits = {k: 0 for k in groups}
    same = total = 0
    for full, step in zip(ref["quality"], inc["quality"]):
        assert (full["passage"],full["input_ids"]) == (step["passage"],step["input_ids"])
        targets = step["input_ids"][1:]
        total += len(targets)
        for key in groups:
            assert len(step[key]["nll"]) == len(step[key]["top1"]) == len(targets)
            assert all(math.isfinite(x) and x >= 0 for x in step[key]["nll"])
            groups[key].extend(step[key]["nll"])
            mode_matches[key] += sum(a == b for a,b in zip(full[key]["top1"],step[key]["top1"]))
            target_hits[key] += sum(a == b for a,b in zip(step[key]["top1"],targets))
        same += sum(a == b for a,b in zip(step["fp32"]["top1"],step["int8"]["top1"]))
    return {"quality_positions":total, "fp32_int8_top1_matches":same,
            "incremental_vs_full_top1_matches":mode_matches,
            "top1_matches_observed_target":target_hits,
            "mean_target_nll_nats":{k:sum(v)/total for k,v in groups.items()}}


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"raw.json"
    inc_path = Path(sys.argv[2]) if len(sys.argv)>2 else HERE/"incremental_raw.json"
    raw = json.loads(path.read_text())
    summary = summarize(raw)
    summary["cached_teacher_forcing"] = score_cache(raw, json.loads(inc_path.read_text()))
    print(json.dumps(summary, indent=2))
