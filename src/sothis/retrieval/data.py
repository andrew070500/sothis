"""The merged planet spectra as pieces of spectrum ready to be compared with a model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis.likelihood_map import CLIP_SIGMA, MIN_PIXELS, trusted_pixels
from ..analysis.pixel_errors import compute_errors
from ..analysis.star_lines import MIN_ERROR, SMOOTH_PIXELS, pieces

TOO_LARGE = 100  # pixels with errors above this many times the median of the night carry nothing (e.g. 1e6 = masked)
REGION_MARGIN = 0.0008  # relative wavelength margin of the model around the data (240 km/s)


def running_mean_filter(weight: np.ndarray):
    """Function that takes the slow variations (weighted running mean, 301 pixels) out of a spectrum."""
    from scipy.ndimage import uniform_filter1d

    weight = weight / weight.max()
    smooth_weight = uniform_filter1d(weight, SMOOTH_PIXELS)
    return lambda x: x - uniform_filter1d(x * weight, SMOOTH_PIXELS) / smooth_weight


@dataclass
class Piece:
    """One stretch of spectrum without a gap, of one night; ``flux`` is filtered already."""
    night: str
    wavelength: np.ndarray  # nm, planet rest frame
    flux: np.ndarray
    error: np.ndarray
    good: np.ndarray  # False: outlier, in the running mean but not in the fit

    def __post_init__(self):
        self.filter = running_mean_filter(1 / self.error ** 2)


def make_pieces(night: str, wavelength, flux, error) -> list[Piece]:
    """Cut one spectrum (sorted, finite, error > 0) at its gaps, filter it and flag outliers."""
    out = []
    for a, b in pieces(wavelength):
        if b - a < MIN_PIXELS:
            continue
        piece = Piece(night, wavelength[a:b], flux[a:b], error[a:b], np.ones(b - a, bool))
        piece.flux = piece.filter(piece.flux)
        ratio = piece.flux / piece.error
        centre = np.median(ratio)
        scatter = 1.48 * np.median(np.abs(ratio - centre))
        if not np.isfinite(scatter) or scatter == 0:
            continue
        piece.good = np.abs(ratio - centre) < CLIP_SIGMA * scatter
        out.append(piece)
    return out


def read_merged(path: str | Path, skip: list[str] | None = None, skip_wavelengths=None) -> list[Piece]:
    """Pieces of every night in a merged planet table (``<night>_<n>.wavelength/.flux/.error`` columns).

    ``skip``: nights (``<date>_<setting>``) or bands (first letter of the setting) to leave out.
    ``skip_wavelengths``: stretches [from, to] in nm to leave out in all nights.
    """
    path = Path(path)
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    labels = [c.removesuffix(".wavelength") for c in table.columns if c.endswith(".wavelength")]
    labels = [x for x in labels if not is_listed(x.rsplit("_", 1)[0], skip or [])]
    if not labels:
        raise ValueError(f"no night left in {path.name}")
    errors = {k: np.asarray(v["error"], float) for k, v in compute_errors(table, labels).items()}
    trusted = trusted_pixels(errors)
    nights: dict[str, list[np.ndarray]] = {}
    for label, error in errors.items():
        nights.setdefault(label.rsplit("_", 1)[0], []).append(error[trusted[label]])
    largest = {n: TOO_LARGE * np.median(np.concatenate(e)) if sum(map(len, e)) else 0 for n, e in nights.items()}
    out: list[Piece] = []
    for label in labels:
        wave, flux = (table[f"{label}.{k}"].to_numpy(float) for k in ("wavelength", "flux"))
        error, night = errors[label], label.rsplit("_", 1)[0]
        smallest = MIN_ERROR if night.rsplit("_", 1)[-1][:1] in ("L", "M") else 0
        good = np.isfinite(wave) & np.isfinite(flux) & trusted[label] & (error > smallest) & (error < largest[night])
        for low, high in skip_wavelengths or []:
            good &= ~((wave >= low) & (wave <= high))
        order = np.argsort(wave[good])
        out += make_pieces(night, *(x[good][order] for x in (wave, flux, error)))
    if not out:
        raise ValueError(f"no usable spectrum in {path.name}")
    return out


def is_listed(night: str, names: list[str]) -> bool:
    """True if ``night`` is named in ``names``, by its name or its band letter."""
    band = night.rsplit("_", 1)[-1][:1].upper()
    return any(night == s or (len(s) == 1 and s.upper() == band) for s in names)


def regions(data: list[Piece]) -> list[tuple[float, float]]:
    """Wavelength ranges [nm] the model has to cover: the data plus a margin, overlapping ones joined."""
    out: list[list[float]] = []
    for lo, hi in sorted((p.wavelength[0] * (1 - REGION_MARGIN), p.wavelength[-1] * (1 + REGION_MARGIN)) for p in data):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(r) for r in out]
