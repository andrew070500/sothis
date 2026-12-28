"""K, H, J: the errors move along the slit together with the flux."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import shift

from sothis.adapters.pycrires import worker

N, COLS, OFFSET = 21, 120, 2.3
ROWS = np.arange(N) - (N - 1) / 2


def write(path, spec, err):
    path.parent.mkdir(exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(spec, name="SPEC"), fits.ImageHDU(err, name="ERR"),
                  fits.ImageHDU(np.broadcast_to(np.linspace(2100, 2110, COLS), spec.shape).copy(), name="WAVE")]).writeto(path, overwrite=True)


@pytest.fixture
def product(tmp_path):
    """One exposure whose star is OFFSET rows from the middle of the slit; the errors follow the star's light."""
    flux = np.broadcast_to(1e4 * np.exp(-0.5 * ((ROWS - OFFSET) / 1.2) ** 2)[:, None], (1, 2, N, COLS)).copy()
    err = np.sqrt(flux + 100)
    write(tmp_path / "custom_extract_2d" / "cr2res_combinedA_000_extr2d.fits", flux, err)
    return tmp_path, flux, err


class Pycrires:
    """fit_gaussian as in pycrires 0.5.1: the flux is moved, the errors are not."""
    def __init__(self, folder, moves_errors=False):
        self.product_folder, self.moves_errors = Path(folder), moves_errors

    def fit_gaussian(self, nod_ab, extraction_input):
        with fits.open(self.product_folder / extraction_input / f"cr2res_combined{nod_ab}_000_extr2d.fits") as hdu:
            spec, err = hdu[1].data.astype(float), hdu[2].data.astype(float)
        move = (0, 0, -OFFSET, 0)
        write(self.product_folder / "fit_gaussian" / f"spectra_nod_{nod_ab}_000_center.fits", shift(spec, move, order=3),
              shift(err, move, order=1, mode="nearest") if self.moves_errors else err)


def errors(folder):
    return fits.getdata(folder / "fit_gaussian" / "spectra_nod_A_000_center.fits", "ERR")


def centre(err):
    """Row of the largest error, from its light-weighted mean."""
    w = np.median(err[0, 0], axis=1) ** 2 - 100
    return (w * ROWS).sum() / w.sum()


def test_star_offsets(product):
    _, flux, _ = product
    flux[0, 1] = np.nan  # an order without data
    offsets = worker.star_offsets(flux)
    assert offsets[0, 0] == pytest.approx(OFFSET, abs=1e-6)


def test_errors_follow_the_star(product):
    folder, _, err = product
    assert centre(err) == pytest.approx(OFFSET, abs=0.05)
    worker._fit_gaussian(Pycrires(folder), "A")
    assert centre(errors(folder)) == pytest.approx(0, abs=0.05)
    worker._fit_gaussian(Pycrires(folder), "A")  # the step again: moved once, not twice
    assert centre(errors(folder)) == pytest.approx(0, abs=0.05)


def test_errors_already_moved_are_left_alone(product):
    folder, _, _ = product
    pipe = Pycrires(folder, moves_errors=True)
    pipe.fit_gaussian("A", "custom_extract_2d")
    before = errors(folder)
    worker._fit_gaussian(pipe, "A")
    np.testing.assert_array_equal(errors(folder), before)


def test_shift_interpolates_the_variance():
    err = np.arange(1.0, 6.0)[None, None, :, None]
    moved = worker.shift_errors(err, np.array([[0.5]]))[0, 0, :, 0]
    np.testing.assert_allclose(moved**2, [2.5, 6.5, 12.5, 20.5, 25])  # last row: nearest row
    np.testing.assert_array_equal(worker.shift_errors(err, np.array([[np.nan]])), err)


@pytest.mark.parametrize("restore", [True, False])
def test_nights_reduced_before(product, monkeypatch, restore):
    """Files of an older reduction: moved when the star and planet spectra are made."""
    folder, _, err = product
    monkeypatch.setitem(sys.modules, "pycrires", types.SimpleNamespace(util=types.SimpleNamespace(flag_outliers=lambda x, sigma: x)))
    Pycrires(folder).fit_gaussian("A", "custom_extract_2d")
    residual = np.random.default_rng(6).normal(size=err.shape) * np.linspace(1, 9, N)[:, None]
    scale = residual.std(axis=3, keepdims=True)
    write(folder / "remove_starlight" / "spectra_nod_A_000.fits", residual, err)
    write(folder / "remove_systematics" / "spectra_nod_A_000.fits", residual / scale, err / scale)
    ctx = {"o": {**worker.DEFAULTS, "restore_row_scale": restore}, "product": folder}
    spec, moved = worker.systematics_removed(ctx, folder / "remove_systematics" / "spectra_nod_A_000.fits")
    expected = worker.shift_errors(err, np.full((1, 2), OFFSET))
    np.testing.assert_allclose(moved, expected if restore else expected / scale, rtol=1e-5)
    np.testing.assert_allclose(spec, residual if restore else residual / scale)

    spectrum = fits.getdata(folder / "fit_gaussian" / "spectra_nod_A_000_center.fits", "SPEC")
    write(folder / "correct_wavelengths_2d" / "spectra_nod_A_000_center_corr.fits", spectrum, err)
    star = worker.stellar_model(ctx, "A")
    c = N // 2
    psf = np.clip(star["psfs"][0](star["rows"]), 0, None)
    np.testing.assert_allclose(star["err"][:50], np.sqrt((psf / psf.sum())**2 @ expected[0, 0, c - 2:c + 3, 0] ** 2), rtol=1e-3)


def test_without_the_files_the_errors_are_kept(tmp_path, capsys):
    err = np.ones((1, 1, 5, 3))
    assert worker.errors_with_flux({"product": tmp_path}, "A", 0, err) is err
    assert "WARNING" in capsys.readouterr().out
