import concurrent.futures
import logging
from os import PathLike

import netCDF4
from cftime import num2pydate
from numpy import ma

from ..ceilo import Ceilo
from ..ceilo_raw import CeiloRaw, concatenate_raw
from ..noise import NOISE_FLOORS, remove_noise

NOISE_FLOOR = NOISE_FLOORS["cl61"]


def read_cl61(
    files: str | PathLike | list[str | PathLike],
    calibration_factor: float | None = None,
) -> Ceilo:
    if calibration_factor is None:
        calibration_factor = 1.0
        logging.warning("Using default calibration factor: %s", calibration_factor)
    if isinstance(files, list):
        with concurrent.futures.ProcessPoolExecutor() as executor:
            raw = list(executor.map(_read_file, files))
    else:
        raw = [_read_file(files)]
    concat = concatenate_raw(raw)
    assert concat.p_pol is not None
    assert concat.x_pol is not None

    r2 = (concat.range * 1e-3) ** 2
    beta_raw = concat.beta * calibration_factor
    beta_uncorr = beta_raw / r2
    is_noise, beta_smooth = remove_noise(
        concat.time, concat.range, beta_uncorr, noise_floor=NOISE_FLOOR
    )
    beta = ma.masked_where(is_noise, beta_raw)
    beta_smooth = ma.masked_where(is_noise, beta_smooth)
    depol_raw = concat.x_pol / concat.p_pol
    depol = ma.masked_where(is_noise, depol_raw)

    return Ceilo(
        concat,
        beta_raw=beta_raw,
        beta=beta,
        beta_smooth=beta_smooth,
        depol_raw=depol_raw,
        depol=depol,
        calibration_factor=calibration_factor,
    )


def _read_file(file: str | PathLike) -> CeiloRaw:
    with netCDF4.Dataset(file) as nc:
        time = num2pydate(nc["time"][:], nc["time"].units)
        range = nc["range"][:]
        beta = nc["beta_att"][:]
        zenith_angle = nc["tilt_angle"][:] if "tilt_angle" in nc.variables else None
        p_pol = nc["p_pol"][:]
        x_pol = nc["x_pol"][:]
        return CeiloRaw(
            time, range, beta, 910.55, zenith_angle, p_pol=p_pol, x_pol=x_pol
        )
