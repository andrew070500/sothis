"""Rotational and instrumental broadening of model spectra (PyAstronomy based)."""

import numpy as np
from PyAstronomy.pyasl import rotBroad, fastRotBroad, instrBroadGaussFast

C_KMS = 299792.458


def rotational_broadening(wavelengths, flux, epsilon: float = 0.81, vsini: float = 20.0) -> np.ndarray:
    """Rotationally broaden a spectrum with PyAstronomy's ``fastRotBroad``.

    The rotation kernel has a fixed width in velocity, so the spectrum is
    resampled onto a grid uniform in ln(wavelength) (same number of points),
    broadened there in velocity units with one kernel (exact for every
    wavelength, unlike ``fastRotBroad`` on a linear grid), and interpolated
    back to the input wavelengths. The ends are padded with their edge values.

    wavelengths: increasing, any spacing (e.g. the petitRADTRANS grid).
    epsilon: linear limb-darkening coefficient (0-1; 0.81 from Landman et al. 2023).
    vsini: projected rotational velocity [km/s] (20 from Landman et al. 2023).
    Returns the broadened flux at ``wavelengths``.
    """
    flux = np.asarray(flux, dtype=float)
    if vsini <= 0:
        return flux
    lnw = np.log(np.asarray(wavelengths, dtype=float))
    grid = np.linspace(lnw[0], lnw[-1], len(lnw))
    step = grid[1] - grid[0]
    # pad with the edge values so the convolution does not pull the ends towards zero
    npad = int(np.ceil(vsini / C_KMS / step)) + 2
    padded = np.concatenate([grid[0] - step * np.arange(npad, 0, -1), grid, grid[-1] + step * np.arange(1, npad + 1)])
    on_grid = np.interp(padded, lnw, flux)  # np.interp repeats the edge values outside
    velocity = C_KMS * (1.0 + padded - padded.mean())  # km/s, centred on C_KMS so the kernel width is vsini
    broadened = fastRotBroad(velocity, on_grid, epsilon, vsini, effWvl=C_KMS)[npad:-npad]
    return np.interp(lnw, grid, broadened)


def instrGaussBroad(wavelengths: np.ndarray, flux: np.ndarray, resolution: int = 100_000, edgeHandling: str = 'firstlast') -> np.ndarray:
    """
    Apply instrumental broadening to a spectrum using a Gaussian kernel.

    Args:
        wavelengths (np.ndarray): Wavelengths of the spectrum (doesn't need to be evenly spaced)
        flux (np.ndarray)

    Returns:
        np.ndarray: Instrumental broadened spectrum
    """
    return instrBroadGaussFast(wavelengths, flux, resolution, edgeHandling, maxsig=5.0, equid=True)
