"""Verify archived INT8 claims using only the standard library."""
import json
from pathlib import Path
import subprocess
import sys


def test_summary_from_raw_records():
    folder = Path(__file__).parent
    actual = subprocess.check_output([sys.executable, "-I", str(folder/"analyze.py")])
    assert json.loads(actual) == json.loads((folder/"summary.json").read_text())
