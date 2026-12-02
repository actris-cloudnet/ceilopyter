import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from numpy.testing import assert_allclose

from ceilopyter.noise import rolling_mean_std


def test_rolling_mean_std_eye():
    eye = np.eye(3)
    mean, std = rolling_mean_std(eye, (3, 3))
    # The centre window spans the whole matrix, so its mean is the average 1/3.
    assert mean[1, 1] == pytest.approx(1 / 3)
    assert std[1, 1] == pytest.approx(np.sqrt(1 / 3 - (1 / 3) ** 2))
    # Entries of np.eye are 0 or 1, so x^2 == x and std == sqrt(mean - mean^2).
    assert_allclose(std, np.sqrt(mean - mean**2))


def test_rolling_mean_std_random():
    rng = np.random.default_rng(0)
    arr = rng.normal(1e-6, 2e-7, (30, 25))
    window = (5, 7)
    mean, std = rolling_mean_std(arr, window)
    pad = ((window[0] // 2, window[0] // 2), (window[1] // 2, window[1] // 2))
    padded = np.pad(arr, pad, "reflect")
    windows = sliding_window_view(padded, window)
    assert_allclose(mean, np.mean(windows, axis=(-2, -1)), rtol=1e-12, atol=1e-18)
    assert_allclose(std, np.std(windows, axis=(-2, -1)), rtol=1e-12, atol=1e-18)


def test_rolling_mean_std_constant():
    mean, std = rolling_mean_std(np.full((6, 6), 3.0), (3, 5))
    assert_allclose(mean, 3.0)
    assert_allclose(std, 0.0)
