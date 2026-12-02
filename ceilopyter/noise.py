import datetime
import math

import numpy as np
import numpy.typing as npt
from numpy import ma
from scipy.ndimage import gaussian_filter, uniform_filter

from ceilopyter import utils

NOISE_FLOORS: dict[str, float] = {
    "cl31": 4e-7,
    "cl51": 8e-8,
    "cl61": 2e-8,
    "chm15k": 5e-8,
    "cs135": 1e-7,
    "ct25k": 6e-8,
}


def remove_noise(
    time: npt.NDArray,
    rng: npt.NDArray[np.floating],
    beta_uncorr: npt.NDArray[np.floating],
    noise_floor: float,
    cloud_mask: npt.NDArray[np.bool] | None = None,
    snr_limit: float = 5,
    filter_above_negative: bool = False,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.floating]]:
    n_range = len(rng)
    zero_ranges = np.all(beta_uncorr == 0, axis=0)
    n_zeros = np.argmax(~zero_ranges[::-1])

    is_negative = beta_uncorr < 0

    if filter_above_negative:
        is_above_negative = _mask_low_values_above_consequent_negatives(beta_uncorr)
        beta_uncorr = np.where(is_above_negative, noise_floor, beta_uncorr)

    smooth, smooth_uncorr = _calc_beta_smooth(time, rng, beta_uncorr)

    fraction = 0.1
    n_top_gates = round(n_range * fraction)
    beta_top = (
        ma.masked_where(cloud_mask, smooth_uncorr)
        if cloud_mask is not None
        else smooth_uncorr
    )
    beta_top = beta_top[:, n_range - n_zeros - n_top_gates : n_range - n_zeros]
    noise = ma.std(beta_top, axis=1)
    noise = utils.interpolate_masked(noise)
    noise = np.maximum(noise, noise_floor)
    snr = smooth_uncorr / noise[:, np.newaxis]
    is_noise = snr < snr_limit

    return is_noise | is_negative, smooth


def _calc_beta_smooth(
    time: npt.NDArray[np.floating],
    rng: npt.NDArray[np.floating],
    beta_uncorr: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    cloud_mask, cloud_values, cloud_limit = _calc_naive_cloud_mask(beta_uncorr)

    beta_uncorr = np.where(cloud_mask, cloud_limit, beta_uncorr)
    sigma = _calc_sigma_units(time, rng)
    smooth_uncorr = gaussian_filter(beta_uncorr, sigma)
    smooth_uncorr[cloud_mask] = cloud_values

    smooth = smooth_uncorr * (rng * 1e-3) ** 2
    return smooth, smooth_uncorr


def _calc_sigma_units(
    time: npt.NDArray,
    rng: npt.NDArray[np.floating],
    sigma_minutes: float = 1,
    sigma_meters: float = 10,
) -> tuple[float, float]:
    """Calculates Gaussian peak std parameters.

    The amount of smoothing is hard coded. This function calculates how many
    steps in time and height corresponds to this smoothing.

    Args:
        time: Time.
        rng: Range (m).
        sigma_minutes: Smoothing in minutes.
        sigma_meters: Smoothing in meters.

    Returns:
        tuple: Two element tuple containing number of steps in time and height
            to achieve wanted smoothing.
    """
    alt_step = ma.median(np.diff(rng))
    y_std = sigma_meters / alt_step
    if len(time) < 2:
        return 0.0, y_std  # single profile: no time smoothing
    time_step = ma.median(np.diff(time))
    x_std = datetime.timedelta(minutes=sigma_minutes) / time_step
    return x_std, y_std


def rolling_mean_std(
    arr: npt.NDArray[np.floating],
    window_shape: tuple[int, int],
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Calculates rolling mean and standard deviation over 2-D windows.

    Args:
        arr: Input array.
        window_shape: Odd window size in (time, range) steps.

    Returns:
        tuple: Rolling mean and standard deviation, both with the same shape as `arr`.
    """
    mean = uniform_filter(arr, size=window_shape, mode="mirror")
    mean_squared = uniform_filter(arr**2, size=window_shape, mode="mirror")
    variance = np.maximum(mean_squared - mean**2, 0)
    return mean, np.sqrt(variance)


def calc_cloud_mask(
    time: npt.NDArray,
    rng: npt.NDArray[np.floating],
    beta_uncorr: npt.NDArray[np.floating],
) -> npt.NDArray[np.bool]:
    """Find clouds using mean and standard deviation.

    References:
        Kotthaus et al. (2016): Recommendations for processing atmospheric
            attenuated backscatter profiles from Vaisala CL31 ceilometers, Atmos.
            Meas. Tech., 9, 3769–3791, https://doi.org/10.5194/amt-9-3769-2016
    """
    x_std, y_std = _calc_sigma_units(time, rng, 1, 100)
    x_std = max(3, _ceil_odd(x_std))
    y_std = max(3, _ceil_odd(y_std))
    rolling_mean, rolling_std = rolling_mean_std(beta_uncorr, (x_std, y_std))
    rv = ma.divide(rolling_std, rolling_mean) ** 2
    return rv < 1


def _calc_naive_cloud_mask(
    beta_uncorr: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.floating], float]:
    """Naively finds strong clouds from ceilometer backscatter."""
    cloud_limit = 5e-6
    cloud_mask = beta_uncorr > cloud_limit
    return cloud_mask, beta_uncorr[cloud_mask], cloud_limit


def _mask_low_values_above_consequent_negatives(
    beta_uncorr: npt.NDArray,
    n_negatives: int = 5,
    threshold: float = 8e-6,
    n_skip_lowest: int = 5,
) -> npt.NDArray:
    n_time, n_gates = beta_uncorr.shape
    bottom_n_gates = n_gates // 5
    negative_data = beta_uncorr[:, n_skip_lowest : n_skip_lowest + bottom_n_gates] < 0
    n_consequent_negatives = utils.cumsumr(negative_data, axis=1)
    time_indices, alt_indices = np.where(n_consequent_negatives > n_negatives)
    alt_indices += n_skip_lowest
    is_negative = np.zeros(beta_uncorr.shape, dtype=np.bool_)
    for time_ind, alt_ind in zip(time_indices, alt_indices, strict=True):
        profile = beta_uncorr[time_ind, alt_ind:]
        is_negative[time_ind, alt_ind:][profile < threshold] = True
    return is_negative


def _ceil_odd(x):
    return math.ceil(x) | 1
