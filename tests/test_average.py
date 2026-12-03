import datetime

import numpy as np
from numpy import ma

from ceilopyter.average import average_time
from ceilopyter.ceilo import Ceilo
from ceilopyter.ceilo_raw import CeiloRaw


def _ceilo(n_time=6, step_s=10):
    t0 = datetime.datetime(2025, 6, 14, 0, 0, 0)
    times = np.array(
        [t0 + datetime.timedelta(seconds=step_s * i) for i in range(n_time)]
    )
    rng = np.arange(4) * 30.0
    beta = ma.array(np.arange(n_time * 4, dtype=float).reshape(n_time, 4))
    raw = CeiloRaw(times, rng, beta, 910.0)
    return Ceilo(
        raw,
        beta_raw=ma.filled(beta, 0.0),
        beta=beta,
        beta_smooth=beta,
        calibration_factor=1.0,
    )


def test_average_time_bins_and_means():
    c = _ceilo()  # 6 profiles, 10 s apart (0..50 s)
    avg = average_time(c, 30)  # bins [0,30): profiles 0-2, [30,60): profiles 3-5
    assert avg.beta.shape == (2, 4)
    assert np.array_equal(avg.range, c.range)  # range preserved
    assert np.allclose(avg.beta[0], ma.asarray(c.beta)[:3].mean(axis=0))
    assert np.allclose(avg.beta[1], ma.asarray(c.beta)[3:].mean(axis=0))


def test_average_time_handles_missing_depol():
    c = _ceilo()
    assert c.depol is None
    assert average_time(c, 30).depol is None


def _depol_ceilo():
    c = _ceilo()
    p_pol = np.array([[1.0], [3.0], [8.0], [2.0], [2.0], [2.0]]) * np.ones((6, 4))
    x_pol = np.array([[0.5], [0.3], [0.8], [0.2], [0.4], [0.6]]) * np.ones((6, 4))
    raw = CeiloRaw(c.time, c.range, p_pol + x_pol, 910.0, p_pol=p_pol, x_pol=x_pol)
    depol_raw = x_pol / p_pol
    depol = ma.array(depol_raw)
    depol[2] = ma.masked
    return Ceilo(
        raw,
        beta_raw=raw.beta,
        beta=raw.beta,
        beta_smooth=raw.beta,
        calibration_factor=1.0,
        depol=depol,
        depol_raw=depol_raw,
    )


def test_average_time_depol_is_ratio_of_means():
    avg = average_time(_depol_ceilo(), 30)
    assert avg.x_pol is not None
    assert avg.p_pol is not None
    assert avg.depol_raw is not None
    assert np.allclose(avg.p_pol[:, 0], [4.0, 2.0])
    assert np.allclose(avg.x_pol[:, 0], [1.6 / 3, 0.4])
    assert np.allclose(avg.depol_raw[:, 0], [1.6 / 12, 0.2])


def test_average_time_depol_ignores_screened_profiles():
    avg = average_time(_depol_ceilo(), 30)
    assert avg.depol is not None
    assert np.allclose(avg.depol[:, 0], [0.8 / 4, 0.2])


def test_average_time_depol_masked_when_all_screened():
    c = _depol_ceilo()
    assert c.depol is not None
    c.depol[:3] = ma.masked
    avg = average_time(c, 30)
    assert ma.getmaskarray(avg.depol)[0].all()
    assert not ma.getmaskarray(avg.depol)[1].any()


def test_average_time_handles_scalar_zenith():
    # chm15k exposes zenith_angle as a 0-d scalar, which has no time axis.
    c = _ceilo()
    c.zenith_angle = np.array(5.0)
    avg = average_time(c, 30)
    assert avg.beta.shape == (2, 4)
    assert np.ndim(avg.zenith_angle) == 0
