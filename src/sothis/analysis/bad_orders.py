"""Find orders whose spectra can't be trusted, so that preprocess leaves them out (L and M nights).

An order here is one echelle order on one detector. Two things are checked against the star's own
extracted spectrum (cr2res):

* the star has almost no light in the order (for example in the CO2 band near 4.3 micron). There is
  nothing to see in it, and its errors can still look normal.
* the errors of the extracted spectra are far smaller than the star's noise allows. This happens when the
  fit of the star failed in that order: flux and errors both come out several times too small.

Close to the star one such order can get half of the weight of all nights together in a likelihood.
The decision is made once per night from all its extracted spectra, so that every slit row, planet and
anti spectrum loses the same wavelengths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DARK = 0.05  # almost dark: less than this fraction of the light of the night's typical order ...
DARK_SNR = 3  # ... and the brightest pixels (90th percentile) of the star have less than this S/N
SMALL_ERRORS = 0.35  # errors below this fraction of what the star's noise predicts, compared with the night's typical order
MIN_PIXELS = 300  # orders with fewer pixels in a spectrum are not judged by their errors


def star_orders(path: str | Path) -> list[dict]:
    """The star's wavelength, flux and error in every order of a cr2res extracted table, and how much light it has."""
    from astropy.io import fits

    found = []
    with fits.open(path) as hdus:
        for ext in (1, 2, 3):
            data = hdus[ext].data
            for name in data.dtype.names:
                if not name.endswith("_01_WL"):
                    continue
                wave, flux, error = (np.asarray(data[name[:-2] + k], float) for k in ("WL", "SPEC", "ERR"))
                good = np.isfinite(wave) & np.isfinite(flux) & (error > 0)
                if good.any():
                    order = np.argsort(wave[good])
                    wave, flux, error = (x[good][order] for x in (wave, flux, error))
                    found.append({"first": float(wave[0]), "last": float(wave[-1]), "wave": wave, "flux": flux, "error": error,
                                  "light": float(np.percentile(flux, 90)), "snr": float(np.percentile(flux / error, 90))})
    typical = np.median([o["light"] for o in found]) if found else 0
    if not typical > 0:
        raise ValueError(f"{path}: no light of the star in it")
    for o in found:
        o["light"] /= typical
    return sorted(found, key=lambda o: o["first"])


def is_dark(order: dict) -> bool:
    """A faint order whose brightest pixels still have a good S/N (between telluric lines) is not dark."""
    return order["light"] < DARK and order["snr"] < DARK_SNR


def error_ratios(orders: list[dict], wave: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Per order: median of (error of the spectrum / relative error of the star), divided by the median of all orders."""
    out = np.full(len(orders), np.nan)
    good = np.isfinite(wave) & (error > 0)
    wave, error = wave[good], error[good]
    for i, o in enumerate(orders):
        inside = (wave >= o["first"]) & (wave <= o["last"])
        if is_dark(o) or inside.sum() < MIN_PIXELS:
            continue
        flux, noise = (np.interp(wave[inside], o["wave"], o[k]) for k in ("flux", "error"))
        out[i] = np.median(error[inside] * np.maximum(flux, 0) / noise)
    return out / np.nanmedian(out) if np.isfinite(out).any() else out


def find_bad_orders(star: str | Path, spectra: list[str | Path]) -> list[tuple[float, float, str]]:
    """(first nm, last nm, why) of the orders to leave out; ``spectra`` are the night's ``postavg_*.dat`` files."""
    from .preprocess import read_extracted

    orders = star_orders(star)
    ratios = []
    for path in spectra:
        table, all_rows = read_extracted(path)
        for _, spectrum in table.groupby("rho_px") if all_rows else [(0, table)]:
            ratios.append(error_ratios(orders, spectrum["wavelength"].to_numpy(), spectrum["error"].to_numpy()))
    bad = []
    for i, o in enumerate(orders):
        values = [r[i] for r in ratios if np.isfinite(r[i])]
        if is_dark(o):
            bad.append((o["first"], o["last"], f"the star has almost no light ({100 * max(o['light'], 0):.1f}% of a typical order)"))
        elif values and np.median(values) < SMALL_ERRORS:
            bad.append((o["first"], o["last"], f"errors {1 / np.median(values):.1f} times smaller than the star's noise allows"))
    return bad


def outside(wave: np.ndarray, bad: list[tuple[float, float, str]]) -> np.ndarray:
    """True where ``wave`` is in none of the ``bad`` orders."""
    keep = np.ones(len(wave), bool)
    for first, last, _ in bad:
        keep &= (wave < first) | (wave > last)
    return keep
