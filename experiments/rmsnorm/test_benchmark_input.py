"""A bad output outside the small edge cases must never reach the timer."""
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("triton")
from experiments.rmsnorm import check


def test_rejects_bad_last_row_on_timed_input(tmp_path):
    reference = check.configure_reference(tmp_path)

    def wrong_last_row(x, weight):
        result = torch.nn.functional.rms_norm(x, (x.shape[1],), weight, eps=1e-5)
        result[-1, 0] += 1
        return result

    with patch.object(check, "run_kernel", wrong_last_row), pytest.raises(AssertionError):
        check.checked_benchmark_methods("cpu", reference)
