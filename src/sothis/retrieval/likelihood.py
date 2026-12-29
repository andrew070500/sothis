"""Likelihood of the spectra given a model, with the scales nobody knows fitted on the way.

For every piece of spectrum with filtered flux f, filtered model m and errors e:

    chi2(a) = sum (f - a m)^2 / e^2        lnL = -N/2 ln(chi2 / N)

``a`` is one flux scale per night (or one for all nights): it absorbs an error in the
flux calibration and the planet's radius. The size of the errors is not trusted
either: every piece has its own error scale s, already replaced above by its best
value s^2 = chi2 / N. Both are set to their best value and not sampled, so
they cost no parameters. If the radius R (Jupiter radii) is a parameter, ``a`` is no longer
free: lnL loses ((a - R^2) / (error R^2))^2 / 2, with the relative error of the flux calibration,
for all nights but those of ``free_flux``. ``noise_factor`` F divides lnL of the spectra by F^2: noise
that is shared between pixels and leftovers of the reduction make the formal lnL too large. Noise that is correlated between pixels is not accounted for: the
uncertainties of the result are too small by some amount. F can differ between bands or nights.
"""

from __future__ import annotations

import numpy as np

from .data import Piece, is_listed
from .forward import C_KMS, Grid


def noise_factor_of(night: str, factor: float | dict[str, float]) -> float:
    """The noise factor of ``night``: one number, or {all: , band letter or night name: }; a night name comes first."""
    if not isinstance(factor, dict):
        return factor
    if night in factor:
        return factor[night]
    return next((f for name, f in factor.items() if is_listed(night, [name])), factor["all"])


class Likelihood:
    """Compares a model spectrum on ``grid`` with all pieces of ``data``."""

    def __init__(self, data: list[Piece], grid: Grid, flux_scale: str = "night", flux_error: float = 0.1,
                 free_flux: list[str] | None = None, noise_factor: float | dict[str, float] = 1.0):
        self.data, self.grid, self.flux_error = data, grid, flux_error
        self.weight = np.array([1 / noise_factor_of(p.night, noise_factor) ** 2 for p in data])  # of lnL, per piece
        self.nights = sorted({p.night for p in data})
        self.group = np.array([self.nights.index(p.night) if flux_scale == "night" else 0 for p in data])
        self.n_scales = int(self.group.max()) + 1
        # nights (names or band letters) whose scale the radius does not set
        self.tied = np.ones(self.n_scales)
        for night in self.nights if flux_scale == "night" else []:
            if is_listed(night, free_flux or []):
                self.tied[self.nights.index(night)] = 0
        # positions of all pixels on the model grid, once; a velocity only shifts them
        self.position = np.concatenate([grid.positions(p.wavelength) for p in data])
        if np.isnan(self.position).any():
            raise ValueError("the model does not cover all wavelengths of the data")
        self.cuts = np.cumsum([0] + [len(p.flux) for p in data])
        self.n = np.array([p.good.sum() for p in data])
        self.ff = np.array([((p.flux / p.error)[p.good] ** 2).sum() for p in data])
        self.over_e2 = [np.where(p.good, 1 / p.error ** 2, 0) for p in data]
        self.lnl0 = float((-0.5 * self.weight * self.n * np.log(self.ff / self.n)).sum())  # no planet at all

    def filtered(self, spectrum: np.ndarray, velocity: float) -> list[np.ndarray]:
        """The model at the pixels of every piece, moved by ``velocity`` [km/s] and filtered as the data."""
        position = self.position - np.log1p(velocity / C_KMS) / self.grid.step
        index = position.astype(int)
        part = position - index
        at_pixels = spectrum[index] * (1 - part) + spectrum[index + 1] * part
        return [p.filter(at_pixels[a:b]) for p, a, b in zip(self.data, self.cuts[:-1], self.cuts[1:])]

    def fit(self, spectrum: np.ndarray, velocity: float, radius: float | None = None) -> dict[str, np.ndarray | float]:
        """Best flux scales, error scales and lnL (relative to no planet) for one model."""
        expected = 0.0 if radius is None else radius ** 2
        tie = 0.0 * self.tied if radius is None else self.tied / (self.flux_error * expected) ** 2
        models = self.filtered(spectrum, velocity)
        fm = np.array([(p.flux * m * w).sum() for p, m, w in zip(self.data, models, self.over_e2)])
        mm = np.array([(m * m * w).sum() for m, w in zip(models, self.over_e2)])
        s2 = self.ff / self.n
        for _ in range(50):
            top = np.bincount(self.group, self.weight * fm / s2, self.n_scales) + tie * expected
            bottom = np.bincount(self.group, self.weight * mm / s2, self.n_scales) + tie
            scale = np.where((bottom > 0) & (top > 0), top / np.where(bottom > 0, bottom, 1), 0)  # never negative
            a = scale[self.group]
            new = np.maximum(self.ff - 2 * a * fm + a * a * mm, 1e-300) / self.n
            done = np.allclose(new, s2, rtol=1e-10)
            s2 = new
            if done:
                break
        bottom = np.bincount(self.group, self.weight * mm / s2, self.n_scales) + tie
        penalty = 0.5 * float((tie * (scale - expected) ** 2).sum())
        with np.errstate(divide="ignore"):
            return {"lnl": float((-0.5 * self.weight * self.n * np.log(s2)).sum()) - self.lnl0 - penalty, "scale": scale,
                    "scale_error": 1 / np.sqrt(bottom), "error_scale": np.sqrt(s2),
                    "piece_lnl": self.weight * 0.5 * self.n * np.log(self.ff / self.n / s2)}

    def __call__(self, spectrum: np.ndarray, velocity: float, radius: float | None = None) -> float:
        value = self.fit(spectrum, velocity, radius)["lnl"]
        return value if np.isfinite(value) else -1e100
