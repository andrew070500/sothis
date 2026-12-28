"""Which error every pixel of a merged table gets (used by the CCF, the likelihood map and the retrieval)."""

from __future__ import annotations

import numpy as np


def scatter_floor(error, n_pixels=51, fraction=0.5):
    """Scatter between a few exposures can be tiny by chance: never below half the median of the neighbouring pixels."""
    return np.maximum(error, fraction * error.rolling(n_pixels, center=True, min_periods=1).median())


def compute_errors(spectra, chunk_labels):
    """Collect the per-pixel error of every chunk.

    Returns ``{chunk_label: {'error': Series, 'wavelength': Series}}``. K-band
    chunks (except 2024-10-21_K2166) use the ``.additional_error`` column
    where it exists (the scatter between the exposures, see :func:`scatter_floor`),
    everything else the ``.error`` column.
    """
    errors = {}
    for label in chunk_labels:
        extra = f"{label}.additional_error"
        # older pycrires all-rows files have no additional error
        if "K" in label and "2024-10-21_K2166" not in label and extra in spectra.columns and spectra[extra].notna().any():
            error = scatter_floor(spectra[extra])
        else:
            error = spectra[f"{label}.error"]
        errors[label] = {"error": error, "wavelength": spectra[f"{label}.wavelength"]}
    return errors
