"""Check the evidence and ensure suffix indexing survives a schedule change."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def test_archived_summary():
    summary = subprocess.check_output([sys.executable, "-I", str(HERE / "analyze.py")])
    assert summary == (HERE / "summary.json").read_bytes()


def test_absolute_target_alignment():
    spec = importlib.util.spec_from_file_location("prefill_analysis", HERE / "analyze.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    row = {"input_ids": list(range(20)), "runs": {}}
    for p in (1, 16):
        row["runs"][str(p)] = {v: {"top1": list(range(p, 20)), "nll": [1.0] * (20-p)}
                               for v in ("fp32", "int8")}
    row["runs"]["16"]["int8"]["top1"][0] = 100
    at_boundary = analysis.compare([row], 16, lambda r: [16])
    common = analysis.compare([row], 16, lambda r: range(17, 20))
    assert at_boundary["fp32_int8_agree"] == 0
    assert at_boundary["baseline_fp32_int8_agree_same_targets"] == 1
    assert common["fp32_int8_agree"] == common["int8_agrees_with_own_sequential"] == 3
