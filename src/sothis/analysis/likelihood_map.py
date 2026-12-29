"""Likelihood weights: every pixel counts according to its own noise.

For the detection map (``map_weights: likelihood``) and the planet spectra (``night_weights: likelihood``).

For one slit row and one velocity the model m (shifted by that velocity) is fitted
to the spectrum f with a free strength. With slow variations taken out of both,

    num = sum(f * m / error^2)        norm = sum(m^2 / error^2)

and the fit improves the log-likelihood by num^2 / (2 norm). The sums of all pieces
and nights are simply added, so no weights per night are needed and the
planet's position is not used. The map shows num / sqrt(norm), divided by its scatter in the mirror
row, because the real scatter is larger than the error bars say.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .star_lines import C_KMS, MIN_ERROR, SMOOTH_PIXELS, pieces

MIN_PIXELS = 400  # shorter pieces of spectrum are left out
CLIP_SIGMA = 4  # pixels further off than this are left out
TOO_SMALL = 0.2  # pixels with errors below this fraction of the night's median error are left out, see trusted_pixels
MODEL_MARGIN = 0.0015  # relative wavelength margin of the model around a piece (450 km/s)


def trusted_pixels(errors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Which pixels to use, per label (``<date>_<setting>_<number>``).

    Some stretches of a night have flux and errors that are many times too small. With weights of 1/error^2
    they would outweigh all other nights, so pixels with an error below ``TOO_SMALL`` times the median error of that night (same row) are left out.
    """
    nights: dict[str, list[np.ndarray]] = {}
    for label, error in errors.items():
        nights.setdefault(label.rsplit("_", 1)[0], []).append(error[np.isfinite(error) & (error > 0)])
    limit = {night: TOO_SMALL * np.median(np.concatenate(e)) if sum(map(len, e)) else 0 for night, e in nights.items()}
    return {label: np.isfinite(error) & (error > limit[label.rsplit("_", 1)[0]]) for label, error in errors.items()}


def piece_sums(wave, flux, error, model_wave, model, velocities) -> np.ndarray:
    """(3, n_velocities): num and norm of one piece of spectrum, and num for the unshifted model instead of the flux.

    The errors are scaled to the piece's real scatter.
    """
    from scipy.ndimage import uniform_filter1d

    weight = 1 / error ** 2
    scale = weight.max()
    weight = weight / scale
    smooth_weight = uniform_filter1d(weight, SMOOTH_PIXELS)

    def fast(x):
        return x - uniform_filter1d(x * weight, SMOOTH_PIXELS) / smooth_weight

    near = (model_wave > wave[0] * (1 - MODEL_MARGIN)) & (model_wave < wave[-1] * (1 + MODEL_MARGIN))
    out = np.zeros((3, len(velocities)))
    if near.sum() < 2:
        return out
    log_model, model = np.log(model_wave[near]), model[near]
    flux = fast(flux)
    ratio = flux / error
    scatter = 1.48 * np.median(np.abs(ratio - np.median(ratio)))
    if not np.isfinite(scatter) or scatter == 0:
        return out
    good = np.abs(ratio) < CLIP_SIGMA * scatter
    log_wave = np.log(wave)
    at_rest = fast(np.interp(log_wave, log_model, model))
    for i, v in enumerate(velocities):
        shifted = fast(np.interp(log_wave - v / C_KMS, log_model, model))
        out[:2, i] = (flux * shifted * weight)[good].sum(), (shifted ** 2 * weight)[good].sum()
        out[2, i] = (at_rest * shifted * weight)[good].sum()
    return out * scale / scatter ** 2


def table_sums(spectra: pd.DataFrame, errors: dict[str, dict[str, pd.Series]], models: dict[str, tuple[np.ndarray, np.ndarray]],
               velocities: np.ndarray) -> dict[str, np.ndarray]:
    """The sums of :func:`piece_sums` for every label of ``models`` ({label: (wavelength, contrast)}), added over its pieces."""
    pixel_errors = {label: np.asarray(errors[label]["error"], float) for label in models}
    trusted = trusted_pixels(pixel_errors)
    out = {}
    for label, error in pixel_errors.items():
        out[label] = np.zeros((3, len(velocities)))
        wave, flux = (spectra[f"{label}.{k}"].to_numpy(float) for k in ("wavelength", "flux"))
        smallest = 0 if "_K" in label else MIN_ERROR  # K-band errors are much smaller, above all close to the star
        good = np.isfinite(wave) & np.isfinite(flux) & trusted[label] & (error > smallest)
        order = np.argsort(wave[good])
        wave, flux, error = (x[good][order] for x in (wave, flux, error))
        for a, b in pieces(wave):
            if b - a >= MIN_PIXELS:
                out[label] += piece_sums(wave[a:b], flux[a:b], error[a:b], *models[label], velocities)
    return out


def row_sums(spectra: pd.DataFrame, errors: dict[str, dict[str, pd.Series]], model: pd.DataFrame,
             velocities: np.ndarray) -> np.ndarray:
    """(2, n_velocities): num and norm of one slit row, added over all its nights and pieces.

    ``spectra`` has ``<label>.wavelength`` and ``<label>.flux`` columns; ``errors`` comes from
    ``compute_errors``; ``model`` is the model table (contrast if it has a stellar flux).
    """
    contrast = model["flux"] / model["stellar_flux"] if "stellar_flux" in model else model["flux.no_baseline"]
    one = model["wavelength"].to_numpy(float), contrast.to_numpy(float)
    total = sum(table_sums(spectra, errors, dict.fromkeys(errors, one), velocities).values(), np.zeros((3, len(velocities))))[:2]
    if not (total[1] > 0).all():
        raise RuntimeError("no usable spectrum in this row")
    return total


def finish_rows(results: list[dict[str, Any]], mirror: dict[str, str], peak_kms: float) -> None:
    """Turn the sums of every row into S/N curves, in place; ``mirror`` gives each row's mirror row."""
    ok = {str(r["row"]): r for r in results if r["status"] == "ok"}
    for r in ok.values():
        outside = np.abs(r["velocity"]) > peak_kms + 30
        curve = r["sums"][0] / np.sqrt(r["sums"][1])
        r["ccf"] = curve - np.median(curve[outside])
    for row, r in ok.items():
        inside = np.abs(r["velocity"]) <= peak_kms
        outside = np.abs(r["velocity"]) > peak_kms + 30
        other = ok.get(mirror.get(row, row), r)["ccf"]  # as in the other maps: no mirror row -> the row itself
        ccf, sigma = r["ccf"], other[outside].std()
        r["noise_sigma"] = sigma
        r["snr_curve"] = ccf / sigma
        r["ccf_peak"] = ccf[inside].max() if ccf[inside].max() > abs(ccf[inside].min()) else ccf[inside].min()
        r["ccf_snr"] = r["ccf_peak"] / sigma
        r["anti_ccf_snr"] = other[inside].max() / sigma
        pd.DataFrame({"row": row, "velocity": r["velocity"], "ccf": ccf, "anti_ccf": other,
                      "snr": r["snr_curve"]}).to_csv(r["result_path"], index=False)
