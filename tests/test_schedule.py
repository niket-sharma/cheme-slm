import math

import pytest

from cheme_slm.config import ScheduleConfig
from cheme_slm.train.schedule import lr_at, phase_at

S = ScheduleConfig(
    peak_lr=1e-3, min_lr=1e-4, warmup_tokens=1000, decay_start_tokens=8000, total_tokens=10000
)


def test_warmup_is_linear_and_never_zero():
    assert lr_at(0, S) > 0
    assert math.isclose(lr_at(499, S), 1e-3 * 500 / 1000)
    assert math.isclose(lr_at(999, S), 1e-3)


def test_stable_phase_is_flat_at_peak():
    assert lr_at(1000, S) == lr_at(5000, S) == lr_at(7999, S) == 1e-3


def test_one_minus_sqrt_decay_shape_and_endpoints():
    assert math.isclose(lr_at(8000, S), 1e-3)
    mid = lr_at(8500, S)  # frac = 0.25 -> sqrt = 0.5
    assert math.isclose(mid, 1e-4 + 9e-4 * 0.5)
    assert math.isclose(lr_at(10000, S), 1e-4)
    assert lr_at(10**9, S) == 1e-4


def test_monotone_non_increasing_after_warmup():
    prev = lr_at(1000, S)
    for t in range(1000, 10001, 50):
        cur = lr_at(t, S)
        assert cur <= prev + 1e-15
        prev = cur


def test_pure_function_of_tokens():
    assert lr_at(4242, S) == lr_at(4242, S)
    with pytest.raises(ValueError):
        lr_at(-1, S)


def test_phase_switches_at_decay_start():
    assert phase_at(7999, S) == "ab" and phase_at(8000, S) == "c"
