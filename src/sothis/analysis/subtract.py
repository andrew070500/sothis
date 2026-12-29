"""Remove a molecule (or any template) from the merged planet spectra before the CCF.

For every night the template is scaled by one factor and subtracted. The factor
is solved, not searched: it is the one that makes the night's weighted CCF with
the template zero at the planet's velocity (0 km/s), which is what tuning the
factor by hand until the S/N is ~0 does. The CCF is the one of
``weighted_ccf_refactored`` (same weights, masks and noise estimate).

Several templates are solved together: each factor is updated with the others
held fixed until none changes. The input spectra are never modified.
"""

from __future__ import annotations

import contextlib
import io
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._paths import ANALYSIS, SCRIPTS

for _p in (ANALYSIS, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from weighted_ccf_refactored import ccf_mask, compute_errors, contrast_models, peak_kms  # noqa: E402

log = logging.getLogger("sothis")

C_KMS = 299792.458
MAX_RESIDUAL = 5.0  # |S/N| left within +-70 km/s above which a night is flagged


@dataclass
class _Chunk:
    """One chunk of one night, prepared for fast CCFs with one template."""
    flux: np.ndarray      # all pixels
    sub: list[np.ndarray]  # every template on those pixels
    keep: np.ndarray      # pixels used in the CCF
    weight: np.ndarray    # pixel weights
    shifted: np.ndarray   # (velocity, kept pixel) normalised template
    info: float           # chunk weight


class NightCCF:
    """Weighted CCF of one night with template ``which``, as a function of the subtracted factors."""

    def __init__(self, spectra, errors, labels, models, which, velocities, err_weight=True):
        """``models``: one ``{chunk_label: template}`` dict per template (see ``contrast_models``)."""
        self.v = np.asarray(velocities, float)
        self.wings = np.abs(self.v) > peak_kms + 30
        self.peak = np.abs(self.v) <= peak_kms
        self.poly = np.vander(self.v, 3)
        self.fit = np.linalg.pinv(self.poly[self.wings])
        self.chunks = [c for c in (self._chunk(spectra, errors, lab, models, which, err_weight) for lab in labels)
                       if c is not None]

    def _chunk(self, spectra, errors, label, models, which, err_weight) -> _Chunk | None:
        """Prepare one chunk; None if ``weighted_ccf_refactored`` gives it no weight."""
        data = spectra[[f"{label}.wavelength", f"{label}.flux"]].dropna()
        if data.empty or label not in models[which] or "H1567_6" in label:
            return None
        wave, flux = data.to_numpy(float).T
        full = models[which][label]
        tpl = full[full["wavelength"].between(wave.min(), wave.max())]
        err_wave, err = errors[label]["wavelength"], errors[label]["error"]
        if tpl.empty or err_wave.dropna().empty or (wave.min() > 4000 and np.std(data[f"{label}.flux"]) < 1e-4):
            return None
        tw = tpl["wavelength"].to_numpy()
        info = np.nansum(np.interp(wave, tw, tpl["weight.mask"]))
        weight = np.interp(wave, tw, tpl["weight.smooth"])
        if err_weight and "H" not in label:
            error = np.interp(wave, err_wave, err)
            # same limits as compute_ccfs: none in K, where the errors are the scatter between exposures
            error[~(error > 0) if "K" in label else error < 5e-6] = np.nan
            weight = weight / error**2
        margin = np.round(self.v.max() / C_KMS * tw.max()) + 1
        keep = (np.asarray(ccf_mask(data[f"{label}.flux"] - flux.mean())) & np.isfinite(weight)
                & (wave >= tw.min() + margin) & (wave <= tw.max() - margin))
        if not info > 0 or keep.sum() < 3:
            return None
        contrast = tpl["contrast.no_baseline"].to_numpy()
        shifted = np.array([np.interp(wave[keep] / (1 + v / C_KMS), tw, contrast) for v in self.v])
        shifted -= shifted.mean(axis=1, keepdims=True)
        norm = np.sqrt((shifted**2).sum(axis=1, keepdims=True))
        if not np.all(norm > 0):
            return None
        sub = [np.interp(wave, m[label]["wavelength"], m[label]["sub"]) for m in models]
        return _Chunk(flux, sub, keep, weight, shifted / norm, float(info))

    def _pixels(self, chunk: _Chunk, factors) -> np.ndarray:
        """Weighted, centred flux of the kept pixels after subtracting ``factors`` x templates."""
        y = chunk.flux - sum((a * s for a, s in zip(factors, chunk.sub)), np.zeros(len(chunk.flux)))
        y = ((y - y.mean()) * chunk.weight)[chunk.keep]
        return y - y.mean()

    def __call__(self, factors) -> np.ndarray:
        """CCF of the night (parabola fitted to the wings removed)."""
        total = np.zeros(len(self.v))
        for c in self.chunks:
            y = self._pixels(c, factors)
            total += c.info * (c.shifted @ y) / np.sqrt((y**2).sum())
        total /= sum(c.info for c in self.chunks)
        return total - self.poly @ (self.fit @ total[self.wings])

    def solve(self, factors, j: int) -> float:
        """Factor of template ``j`` that zeroes the CCF at 0 km/s, the others fixed; nan if there is none."""
        zero = int(np.argmin(np.abs(self.v)))
        others = [0.0 if k == j else a for k, a in enumerate(factors)]

        def at_zero(a: float) -> float:
            return self([a if k == j else b for k, b in enumerate(others)])[zero]

        # start from the solution without the per-chunk normalisation, which is linear
        num = den = 0.0
        for c in self.chunks:
            t = ((c.sub[j] - c.sub[j].mean()) * c.weight)[c.keep]
            num += c.info * c.shifted[zero] @ self._pixels(c, others)
            den += c.info * c.shifted[zero] @ (t - t.mean())
        # its sign can be wrong when a few chunks with large values disagree with the others: only its size is used
        high = abs(2 * num / den) if den else np.nan
        if not high > 0 or not at_zero(0.0) > 0:
            return np.nan
        for _ in range(10):
            if at_zero(high) < 0:
                return float(brentq(at_zero, 0.0, high, rtol=1e-6))
            high *= 2
        return np.nan


def night_of(label: str) -> str:
    """``<date>_<setting>`` of a chunk label ``<date>_<setting>_<chunk>``."""
    return label.rsplit("_", 1)[0]


def subtract_templates(spectra: pd.DataFrame, anti: pd.DataFrame | None, templates: dict[str, pd.DataFrame],
                       planet: str, *, nights=None, min_snr: float = 5.0, factors: dict[str, float] | None = None,
                       velocities=None, err_weight: bool = True):
    """Subtract ``templates`` ({name: model table}) from the merged planet spectra.

    ``nights``: only these nights (default all). ``factors``: fixed factor per
    night (single template). The noise comes from ``anti`` (None: the wings of
    the planet's own CCF).

    Returns ``(spectra, table, curves)``: a copy with the templates removed, one
    row per night and template (factor and S/N before/after), and the S/N curves
    ``{(night, template): (velocities, before, after)}``.
    """
    velocities = np.linspace(-300, 300, 601) if velocities is None else np.asarray(velocities, float)
    if not (velocities.min() < -peak_kms - 30 and velocities.max() > peak_kms + 30):
        raise ValueError(f"the velocity grid must reach beyond +-{peak_kms + 30} km/s")
    factors = factors or {}
    names = list(templates)
    for name, model in templates.items():
        if "stellar_flux" not in model:
            raise ValueError(f"template {name} has no stellar flux (build it with model_options: star_file), "
                             "so it can't be scaled to a contrast spectrum")

    def by_night(table):
        """Chunk labels of a merged table, per night."""
        out: dict[str, list[str]] = {}
        for col in table.columns:
            if col.endswith(".flux"):
                out.setdefault(night_of(col[:-5]), []).append(col[:-5])
        return out

    labels = by_night(spectra)
    anti_labels = by_night(anti) if anti is not None else {}
    wanted = [n for n in sorted(labels) if nights is None or n in nights]
    unknown = sorted(set(factors) - set(wanted))
    if unknown:
        raise ValueError(f"factors given for nights that are not subtracted: {', '.join(unknown)}")
    out = spectra.copy()
    rows, curves = [], {}
    for night in wanted:
        with contextlib.redirect_stdout(io.StringIO()):  # progress bars of the CCF helpers
            errors = compute_errors(spectra, labels[night])
            models = [contrast_models(m, labels[night], planet) for m in templates.values()]
            ccfs = [NightCCF(spectra, errors, labels[night], models, j, velocities, err_weight)
                    for j in range(len(names))]
            noise = []
            for j, ccf in enumerate(ccfs):
                ref = ccf([0.0] * len(names)) if ccf.chunks else np.full(len(velocities), np.nan)
                if anti is not None:
                    side = anti_labels.get(night, [])
                    a = NightCCF(anti, compute_errors(anti, side),
                                 side, [contrast_models(m, side, planet) for m in templates.values()],
                                 j, velocities, err_weight)
                    ref = a([0.0] * len(names)) if a.chunks else np.full(len(velocities), np.nan)
                noise.append(ref[ccf.wings].std(ddof=1))
        before = [c([0.0] * len(names)) / s if c.chunks else np.full(len(velocities), np.nan)
                  for c, s in zip(ccfs, noise)]
        snr = [b[c.peak].max() for b, c in zip(before, ccfs)]
        solution, status = [0.0] * len(names), ["solved"] * len(names)
        for j in range(len(names)):
            if night in factors:
                solution[j], status[j] = factors[night], "fixed"
            elif not snr[j] >= min_snr:
                status[j] = "not detected"
        for _ in range(50):
            previous = list(solution)
            for j in range(len(names)):
                if status[j] == "solved":
                    solution[j] = ccfs[j].solve(solution, j)
                    if not np.isfinite(solution[j]):
                        solution[j], status[j] = 0.0, "no solution"
            if np.allclose(solution, previous, rtol=1e-5, atol=0):
                break
        else:
            raise ValueError(f"{night}: the factors of {', '.join(names)} did not converge "
                             "(templates too similar?)")
        for lab in labels[night]:
            wave = spectra[f"{lab}.wavelength"]
            for a, m in zip(solution, models):
                if a:
                    out[f"{lab}.flux"] = out[f"{lab}.flux"] - a * np.interp(wave, m[lab]["wavelength"], m[lab]["sub"])
        for j, name in enumerate(names):
            after = ccfs[j](solution) / noise[j] if ccfs[j].chunks else before[j]
            inside = np.where(ccfs[j].peak)[0]
            worst = inside[np.argmax(np.abs(after[inside]))]
            rows.append({
                "night": night, "template": name, "status": status[j], "factor": solution[j],
                "snr_before": snr[j], "snr_after_at_0": after[int(np.argmin(np.abs(velocities)))],
                "residual_snr": after[worst], "residual_velocity": velocities[worst],
                "flag": "too much left" if solution[j] and abs(after[worst]) > MAX_RESIDUAL else "",
            })
            curves[night, name] = (velocities, before[j], after)
    return out, pd.DataFrame(rows), curves


def plot_subtraction(table: pd.DataFrame, curves: dict, png: str | Path) -> Path:
    """One panel per subtracted night and template: CCF in S/N before and after."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    used = table[table["factor"] != 0]
    n = max(len(used), 1)
    ncol = min(n, 3)
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.2 * nrow), squeeze=False, sharex=True)
    for ax in axes.flat[len(used):]:
        ax.axis("off")
    if used.empty:
        axes[0][0].text(0.5, 0.5, "nothing subtracted", ha="center", va="center", transform=axes[0][0].transAxes)
    for ax, row in zip(axes.flat, used.itertuples()):
        v, before, after = curves[row.night, row.template]
        ax.axhspan(-MAX_RESIDUAL, MAX_RESIDUAL, color="0.92", lw=0)
        ax.axvline(0, color="0.6", lw=0.8, ls=":")
        ax.plot(v, before, color="0.55", lw=1.2, label="before")
        ax.plot(v, after, color="tab:red", lw=1.4, label="after")
        ax.set_title(f"{row.night}  {row.template} x {row.factor:.3g}", fontsize=10)
        ax.set_xlabel(r"Velocity [km s$^{-1}$]")
        ax.set_ylabel("S/N")
    if not used.empty:
        axes[0][0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    png = Path(png)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png
