"""pycrires leaves every row divided by its scatter; the extraction multiplies it back."""

import sys
import types

import numpy as np
import pytest
from astropy.io import fits

from sothis.adapters.pycrires import worker


@pytest.fixture
def files(tmp_path, monkeypatch):
    util = types.SimpleNamespace(flag_outliers=lambda x, sigma: x)
    monkeypatch.setitem(sys.modules, "pycrires", types.SimpleNamespace(util=util))
    before = np.random.default_rng(1).normal(size=(3, 2, 5, 300)) * np.array([1, 5, 200, 5, 1.0])[:, None]
    scatter = before.std(axis=3, keepdims=True)
    for folder, spec in (("remove_starlight", before), ("remove_systematics", before / scatter)):
        (tmp_path / folder).mkdir()
        err = np.ones_like(before) / (scatter if folder == "remove_systematics" else 1)
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(spec, name="SPEC"), fits.ImageHDU(err, name="ERR")]).writeto(
            tmp_path / folder / "spectra_nod_A_000.fits")
    return tmp_path, before


def test_scale_is_restored(files):
    folder, before = files
    spec, err = worker.systematics_removed(dict(o=dict(worker.DEFAULTS), product=folder),
                                           folder / "remove_systematics" / "spectra_nod_A_000.fits")
    np.testing.assert_allclose(spec, before)
    np.testing.assert_allclose(err, 1)


def test_option_keeps_the_old_units(files):
    folder, _ = files
    o = {**worker.DEFAULTS, "restore_row_scale": False}
    spec, _ = worker.systematics_removed(dict(o=o, product=folder),
                                         folder / "remove_systematics" / "spectra_nod_A_000.fits")
    np.testing.assert_allclose(spec.std(axis=3), 1)
