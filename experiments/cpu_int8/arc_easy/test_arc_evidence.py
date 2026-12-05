"""Protect the committed evidence and scoring details that affect ARC winners."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('analyze_arc', HERE / 'analyze_arc.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_frozen_protocol_and_outputs():
    raw = json.loads((HERE / 'raw.json').read_text())
    assert raw['protocol_sha256'] == hashlib.sha256((HERE / 'PROTOCOL.md').read_bytes()).hexdigest()
    for options, filename in (([], 'summary.json'), (['--csv'], 'predictions.csv')):
        assert subprocess.check_output([sys.executable, '-I', str(HERE / 'analyze_arc.py'), *options]) == (HERE / filename).read_bytes()


def test_mean_full_answer_and_first_tie():
    labels = ['1', '2', '3', '4']
    pred, scores = analysis.prediction(labels, [1, 2, 1, 1], [[-2.], [-1., -2.], [-1.5], [-6.]])
    assert pred == '2' and scores == [-2., -1.5, -1.5, -6.]
    assert analysis.exact_p(0, 0) == 1 and analysis.exact_p(0, 4) == 0.125
