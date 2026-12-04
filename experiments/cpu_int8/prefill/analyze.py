"""Recompute paired, position-matched comparisons from the archived predictions."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PREFILLS = (1, 8, 16)
VARIANTS = ("fp32", "int8")


def validate(rows, old_rows):
    if not rows or len(rows) != len(old_rows):
        raise ValueError("Incomplete passage set")
    for row, old in zip(rows, old_rows, strict=True):
        ids = row["input_ids"]
        if row["passage"] != old["passage"] or ids != old["input_ids"] or len(ids) <= 17:
            raise ValueError("Passage IDs or tokens differ, or common suffix is empty")
        if set(row["runs"]) != {str(p) for p in PREFILLS}:
            raise ValueError("Missing or unexpected prefill configuration")
        for p in PREFILLS:
            for variant in VARIANTS:
                data = row["runs"][str(p)][variant]
                if not (len(data["top1"]) == len(data["nll"]) == len(ids) - p):
                    raise ValueError("A prediction is missing from this suffix")
                if any(type(x) is not int or x < 0 for x in data["top1"]):
                    raise ValueError("Invalid prediction")
                if not all(math.isfinite(x) and x >= 0 for x in data["nll"]):
                    raise ValueError("Invalid negative log likelihood")


def compare(rows, p, positions):
    """For each requested target, align both prefill schedules by target index."""
    fp_ids, int_ids, base_fp, base_int, fp_losses, int_losses = [], [], [], [], [], []
    observed = []
    for row in rows:
        mixed, sequential = row["runs"][str(p)], row["runs"]["1"]
        for target in positions(row):
            slot = target - p
            if slot < 0 or target >= len(row["input_ids"]):
                raise ValueError("Target outside selected suffix")
            observed.append(row["input_ids"][target])
            fp_ids.append(mixed["fp32"]["top1"][slot])
            int_ids.append(mixed["int8"]["top1"][slot])
            base_fp.append(sequential["fp32"]["top1"][target-1])
            base_int.append(sequential["int8"]["top1"][target-1])
            fp_losses.append(mixed["fp32"]["nll"][slot])
            int_losses.append(mixed["int8"]["nll"][slot])
    def matches(left, right):
        return sum(a == b for a, b in zip(left, right, strict=True))
    return {"positions": len(fp_ids), "fp32_int8_agree": matches(fp_ids, int_ids),
            "baseline_fp32_int8_agree_same_targets": matches(base_fp, base_int),
            "fp32_agrees_with_own_sequential": matches(fp_ids, base_fp),
            "int8_agrees_with_own_sequential": matches(int_ids, base_int),
            "fp32_observed_next_token_hits": matches(fp_ids, observed),
            "int8_observed_next_token_hits": matches(int_ids, observed),
            "mean_target_nll_fp32": mean(fp_losses), "mean_target_nll_int8": mean(int_losses)}


def summarize(raw, old):
    if raw["snapshot"] != old["snapshot"] or raw["versions"]["torch"] != old["torch"]:
        raise ValueError("Mismatched snapshot or PyTorch version")
    rows = raw["quality"]
    validate(rows, old["quality"])
    rerun = {}
    for variant in VARIANTS:
        pairs = [(r["runs"]["1"][variant], original[variant])
                 for r, original in zip(rows, old["quality"], strict=True)]
        rerun[variant] = {
            "positions": sum(len(a["top1"]) for a, _ in pairs),
            "matches": sum(x == y for a, b in pairs for x, y in zip(a["top1"], b["top1"], strict=True)),
            "max_abs_nll_difference": max(abs(x-y) for a, b in pairs
                                          for x, y in zip(a["nll"], b["nll"], strict=True))}
    common = {str(p): compare(rows, p, lambda r: range(17, len(r["input_ids"]))) for p in PREFILLS}
    boundary = {str(p): compare(rows, p, lambda r: [p]) for p in (8, 16)}
    split = {str(p): [compare([r], p, lambda r: range(17, len(r["input_ids"])))["fp32_int8_agree"]
                       for r in rows] for p in PREFILLS}
    return {"passages": len(rows), "sequential_vs_archive": rerun, "prefill_boundary": boundary,
            "common_cached_suffix": common, "common_agreements_by_passage": split,
            "common_positions_by_passage": [len(r["input_ids"]) - 17 for r in rows]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", nargs="?", type=Path, default=HERE / "raw.json")
    parser.add_argument("--archived-sequential", type=Path, default=HERE.parent / "incremental_raw.json")
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.raw.read_text()),
                               json.loads(args.archived_sequential.read_text())), indent=2))
