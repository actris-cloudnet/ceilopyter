import logging
from os import PathLike

import numpy as np
import numpy.typing as npt
from numpy import ma

from ..ceilo import Ceilo
from ..ceilo_raw import CeiloRaw, concatenate_raw
from ..common import read_msgs
from ..noise import NOISE_FLOORS, remove_noise
from ..readers.read_cl import read_cl_file

NOISE_FLOOR = NOISE_FLOORS["cl31"]


def read_cl31(
    files: str | PathLike | list[str | PathLike] | CeiloRaw,
    calibration_factor: float | None = None,
    noise_h2: bool = True,
) -> Ceilo:
    if calibration_factor is None:
        calibration_factor = 1.0
        logging.warning("Using default calibration factor: %s", calibration_factor)
    if isinstance(files, CeiloRaw):
        concat = files
    else:
        raw = read_msgs(files, read_cl_file, wavelength=910.0)
        concat = concatenate_raw(raw)

    r2 = (concat.range * 1e-3) ** 2
    beta_calib = concat.beta * calibration_factor
    beta_uncorr = _fix_beta(beta_calib, r2, noise_h2)

    is_noise, beta_smooth = remove_noise(
        concat.time, concat.range, beta_uncorr, noise_floor=NOISE_FLOOR
    )
    beta_raw = beta_uncorr * r2
    beta = ma.masked_where(is_noise, beta_raw)
    beta_smooth = ma.masked_where(is_noise, beta_smooth)

    return Ceilo(
        concat,
        beta_raw=beta_raw,
        beta=beta,
        beta_smooth=beta_smooth,
        calibration_factor=calibration_factor,
    )


def _fix_beta(
    beta: npt.NDArray[np.floating],
    r2: npt.NDArray[np.floating],
    noise_h2: bool,
    r_h2: float = 2.4,
) -> npt.NDArray[np.floating]:
    """Fix beta based on noise_h2 option.

    Args:
        beta: Beta.
        r2: Range squared (km)
        noise_h2: noise_h2 option.
        r_h2: Beta is range corrected up to altitude (km)

    References:
        Kotthaus et al. (2016): Recommendations for processing atmospheric
            attenuated backscatter profiles from Vaisala CL31 ceilometers, Atmos.
            Meas. Tech., 9, 3769–3791, https://doi.org/10.5194/amt-9-3769-2016
    """
    return beta / r2 if noise_h2 else beta / np.minimum(r2, r_h2**2)
