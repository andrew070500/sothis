"""Subtract leftover lines of the star's own spectrum (star + Earth's atmosphere).

The PSF subtraction leaves a small part of the star's lines in every slit row.
Cross-correlated with a water model they give a false signal. For each piece of
spectrum (one detector and order) this fits, weighted by the noise,

    row = a * S + b * dS/dv + c * d2S/dv2

where S is the star's spectrum divided by its continuum, minus 1, and the two
derivatives stand for a small shift and a change in width of the lines, and
subtracts the fit. Every row is treated the same: the planet's position is not used.

Tested with L- and M-band cr2res spectra only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

C_KMS = 299792.458
PIECE_GAP_NM = 1.5  # a larger gap in wavelength starts a new piece
MIN_PIXELS = 300  # shorter pieces are left as they are
SMOOTH_PIXELS = 301  # variations slower than this are ignored in the fit (and kept in the row)
MIN_ERROR = 5e-6  # smaller errors are not real; those pixels are left out


def read_star(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Wavelength and flux of the star from a cr2res extracted table (``NN_01_WL`` / ``NN_01_SPEC``)."""
    from astropy.io import fits

    wave, flux = [], []
    with fits.open(path) as hdus:
        for ext in (1, 2, 3):
            data = hdus[ext].data
            for name in data.dtype.names:
                if name.endswith("_01_WL"):
                    wave.append(np.asarray(data[name], float))
                    flux.append(np.asarray(data[name[:-2] + "SPEC"], float))
    if not wave:
        raise ValueError(f"{path}: no '_01_WL' columns")
    wave, flux = np.concatenate(wave), np.concatenate(flux)
    good = np.isfinite(wave) & np.isfinite(flux)
    wave, flux = wave[good], flux[good]
    order = np.argsort(wave)
    return wave[order], flux[order]


def find_star(star_folder: str | Path, observation: str) -> Path:
    """The star's fits table the collect step put in ``stars/<date>_<setting>/``."""
    folder = Path(star_folder) / observation
    files = sorted(folder.glob("*.fits")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"No stellar .fits file in {folder}; run 'sothis analyse --steps collect' first.")
    return files[0]


def pieces(wavelength: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges of the stretches of spectrum without a gap."""
    if len(wavelength) == 0:
        return []
    cut = np.where(np.diff(wavelength) > PIECE_GAP_NM)[0] + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(wavelength)]))


def star_templates(star_wave: np.ndarray, star_flux: np.ndarray, wavelength: np.ndarray) -> np.ndarray:
    """(3, n) array: the star's lines, their first and their second derivative in velocity."""
    from pybaselines import Baseline

    flux = np.interp(wavelength, star_wave, star_flux)
    out = np.zeros((3, len(wavelength)))
    for a, b in pieces(wavelength):
        if b - a < 100:
            continue
        continuum, _ = Baseline().asls(flux[a:b], lam=1e12, p=0.9)
        with np.errstate(divide="ignore", invalid="ignore"):
            lines = np.clip(flux[a:b] / continuum, 0, 2) - 1
        velocity = np.log(wavelength[a:b]) * C_KMS
        first = np.gradient(lines, velocity)
        out[:, a:b] = lines, first, np.gradient(first, velocity)
    return np.nan_to_num(out)


def subtract_from_row(wavelength, flux, error, templates) -> np.ndarray:
    """``flux`` of one row minus the fitted star lines (``templates`` on the same wavelengths)."""
    from scipy.ndimage import uniform_filter1d

    flux = np.array(flux, dtype=float)
    error = np.asarray(error, dtype=float)
    wavelength = np.asarray(wavelength, dtype=float)
    good = np.where(np.isfinite(flux) & np.isfinite(error) & (error > MIN_ERROR))[0]
    for a, b in pieces(wavelength[good]):
        idx = good[a:b]
        if len(idx) < MIN_PIXELS:
            continue
        weight = 1 / error[idx] ** 2
        weight /= weight.max()
        smooth_weight = uniform_filter1d(weight, SMOOTH_PIXELS)

        def fast(x):
            return x - uniform_filter1d(x * weight, SMOOTH_PIXELS) / smooth_weight

        root = np.sqrt(weight)
        design = np.array([fast(t) * root for t in templates[:, idx]]).T
        norm = np.sqrt((design ** 2).sum(0))
        norm[norm == 0] = 1
        coeff = np.linalg.lstsq(design / norm, fast(flux[idx]) * root, rcond=None)[0] / norm
        flux[idx] -= coeff @ templates[:, idx]
    return flux


def subtract_star_lines(rows: list[pd.DataFrame], star: tuple[np.ndarray, np.ndarray]) -> list[pd.DataFrame]:
    """Subtract the star's lines from every row (each sorted by wavelength); returns new tables."""
    grid = np.unique(np.concatenate([row["wavelength"].to_numpy(float) for row in rows]))
    templates = star_templates(star[0], star[1], grid)
    out = []
    for row in rows:
        row = row.copy()
        wave = row["wavelength"].to_numpy(float)
        row["flux"] = subtract_from_row(wave, row["flux"], row["error"], templates[:, np.searchsorted(grid, wave)])
        out.append(row)
    return out
