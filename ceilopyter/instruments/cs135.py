import logging
from os import PathLike

from numpy import ma

from ceilopyter.ceilo_raw import CeiloRaw, concatenate_raw

from ..ceilo import Ceilo
from ..common import read_msgs
from ..noise import NOISE_FLOORS, remove_noise
from ..readers.read_cs import read_cs_file

NOISE_FLOOR = NOISE_FLOORS["cs135"]


def read_cs135(
    files: str | PathLike | list[str | PathLike] | CeiloRaw,
    calibration_factor: float | None = None,
) -> Ceilo:
    if calibration_factor is None:
        calibration_factor = 1.0
        logging.warning("Using default calibration factor: %s", calibration_factor)
    if isinstance(files, CeiloRaw):
        concat = files
    else:
        raw = read_msgs(files, read_cs_file, wavelength=905.0)
        concat = concatenate_raw(raw)

    r2 = (concat.range * 1e-3) ** 2
    beta_raw = concat.beta * calibration_factor
    beta_uncorr = beta_raw / r2
    is_noise, beta_smooth = remove_noise(
        concat.time, concat.range, beta_uncorr, noise_floor=NOISE_FLOOR
    )
    beta = ma.masked_where(is_noise, beta_raw)
    beta_smooth = ma.masked_where(is_noise, beta_smooth)

    return Ceilo(
        concat,
        beta_raw=beta_raw,
        beta=beta,
        beta_smooth=beta_smooth,
        calibration_factor=calibration_factor,
    )
