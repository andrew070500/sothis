"""Compare the errors of an extracted spectrum with the real scatter of its flux, and rescale them if wanted.

The errors that come with the spectra can be too small (leftover starlight and tellurics are
not in them) or too large. The factor of a spectrum is the robust scatter of
(flux - running mean) / error: 1 when the errors are right, 2 when the flux scatters twice as
much as the errors say. One factor is used for the whole spectrum, so pixels keep their
relative errors, and the lines of a planet, much weaker than the noise of a pixel, don't matter.

The CCF does not depend on a common factor. It matters for everything that compares nights by
their errors: likelihoods and retrievals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

COLUMNS = ("error", "additional_error")
SMOOTH_PIXELS = 301
MAX_RATIO = 1.5  # factors outside 1/1.5 .. 1.5 give a warning
MIN_POINTS = 300


def _factor(flux: np.ndarray, error: np.ndarray) -> float:
    good = np.isfinite(flux) & np.isfinite(error) & (error > 0)
    if good.sum() < MIN_POINTS:
        return np.nan
    flux, error = flux[good], error[good]
    ratio = (flux - uniform_filter1d(flux, SMOOTH_PIXELS)) / error
    return float(1.4826 * np.median(np.abs(ratio - np.median(ratio))))


def error_factors(result: pd.DataFrame, all_rows: bool = False) -> dict[str, float]:
    """{error column: scatter / error} of a preprocessed spectrum; all rows: the median over the rows."""
    rows = [r for _, r in result.groupby("rho_px")] if all_rows else [result]
    out = {}
    for column in COLUMNS:
        if column not in result or not result[column].notna().any():
            continue
        values = [_factor(r["flux.no_baseline"].to_numpy(float), r[column].to_numpy(float)) for r in rows]
        values = [v for v in values if np.isfinite(v) and v > 0]
        if values:
            out[column] = float(np.median(values))
    return out


def used_column(factors: dict[str, float], label: str) -> str | None:
    """The error column the CCF uses: the scatter between the exposures in K, if there is one."""
    setting = label.split("/")[0].rsplit("_", 1)[-1]
    if setting.startswith("K") and "additional_error" in factors:
        return "additional_error"
    return "error" if "error" in factors else None


def check_errors(result: pd.DataFrame, all_rows: bool, label: str, rescale: bool) -> str | None:
    """Warning text if errors and scatter do not agree; with ``rescale`` the errors in ``result`` are corrected."""
    factors = error_factors(result, all_rows)
    column = used_column(factors, label)
    if rescale:
        for name, factor in factors.items():
            result[name] = result[name] * factor
    if column is None or 1 / MAX_RATIO <= factors[column] <= MAX_RATIO:
        return None
    return (f"{label}: the flux scatters {factors[column]:.2f} times as much as its errors say; "
            + ("errors rescaled to the scatter" if rescale else "errors not changed (analyse.errors: scatter rescales them)"))
