"""L and M errors: noise of both nod positions, NDIT readouts averaged in a raw frame; optional flat."""
import ast
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from scipy.interpolate import LSQBivariateSpline

import sothis

SCRIPT = Path(sothis.__file__).parent / "extraction" / "PSF_subtraction_all_rows.py"
G, R = 2.15, 5.99 * 2.15  # gain and read noise of the script


@pytest.fixture
def script():
    # The script imports its helpers by file name, so load only what is needed.
    names = {"noise_image", "number_of_readouts", "make_fluxlist", "GAIN", "RON", "FLAT"}
    body = [n for n in ast.parse(SCRIPT.read_text()).body
            if getattr(n, "name", None) in names or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names)]
    scope = {"np": np, "fits": fits, "LSQBivariateSpline": LSQBivariateSpline}
    exec(compile(ast.Module(body, []), str(SCRIPT), "exec"), scope)
    return scope


def raw(path, counts, ndit=None):
    head = fits.PrimaryHDU()
    if ndit is not None:
        head.header["HIERARCH ESO DET NDIT"] = ndit
    fits.HDUList([head, *(fits.ImageHDU(np.asarray(counts, "float32"), name=f"CHIP{i}.INT1") for i in (1, 2))]).writeto(path)
    return str(path)


def test_both_nods_and_ndit(tmp_path, script):
    a = raw(tmp_path / "a.fits", np.full((4, 5), 1000.0), 6)
    b = raw(tmp_path / "b.fits", np.full((4, 5), -400.0), 6)  # negative counts have the noise of their size
    expected = np.sqrt((1000 * G + R**2 + 400 * G + R**2) / 6) / G
    np.testing.assert_allclose(script["noise_image"]([a, b], 1), expected)


def test_errors_are_the_real_scatter(tmp_path, script):
    rng = np.random.default_rng(3)
    ndit, level = 8, 500.0  # counts; every readout has photon and read noise
    def frame():
        return ((rng.poisson(level * G, (ndit, 300, 300)) + rng.normal(0, R, (ndit, 300, 300))) / G).mean(0)
    a, b = frame(), frame()
    error = script["noise_image"]([raw(tmp_path / "a.fits", a, ndit), raw(tmp_path / "b.fits", b, ndit)], 1)
    assert np.std(a - b) == pytest.approx(np.median(error), rel=0.02)


@pytest.mark.parametrize("ndit,warns", [(1, False), (None, True), (0, True), ("bad", True)])
def test_ndit_one_or_missing(tmp_path, script, capsys, ndit, warns):
    frame = raw(tmp_path / "a.fits", np.full((4, 5), 100.0), ndit)
    np.testing.assert_allclose(script["noise_image"]([frame], 1), np.sqrt(100 * G + R**2) / G)
    assert ("no valid ESO DET NDIT" in capsys.readouterr().out) == warns


def test_extraction_passes_both_raw_frames():
    source = SCRIPT.read_text()
    assert "for letter in (lead_letter, bg_letter)" in source
    assert "make_fluxlist(dataname, countnames," in source


@pytest.fixture
def night(tmp_path):
    """One small order on two detectors of an A-B image with the tables make_fluxlist reads."""
    rows, cols = 60, 400
    rng = np.random.default_rng(4)
    head = fits.PrimaryHDU()
    head.header["HIERARCH ESO SEQ CUMOFFSETY"] = 5.0
    empty = np.zeros((rows, cols))
    f = {k: str(tmp_path / f"{k}.fits") for k in ("data", "trace", "norm", "flat")}
    fits.HDUList([head, *(fits.ImageHDU(x) for _ in "12" for x in (rng.normal(100, 5, (rows, cols)), empty))]).writeto(f["data"])
    coefficients = {"All": [30, 0, 0], "Lower": [10, 0, 0], "Upper": [50, 0, 0], "SlitPolyA": [0, 1, 0],
                    "SlitPolyB": [0, 0, 0], "Wavelength": [3500, 0.01, 0]}
    fits.HDUList([fits.PrimaryHDU(), *2 * [fits.BinTableHDU.from_columns(
        [fits.Column(name=k, format="3D", array=np.array([v], float)) for k, v in coefficients.items()])]]).writeto(f["trace"])
    wave = np.linspace(3499, 3505, cols)
    fits.HDUList([fits.PrimaryHDU(), *2 * [fits.BinTableHDU.from_columns(
        [fits.Column(name=n, format="D", array=a) for n, a in (("SPEC", np.ones(cols)), ("ERR", np.ones(cols)), ("WL", wave))])]]).writeto(f["norm"])
    flats = rng.normal(1, 0.05, (2, rows, cols))
    flats[:, 30, 200], flats[:, 31, 201] = np.nan, 0  # bad pixels
    # the layout of the cr2res product: an error image after every detector
    fits.HDUList([fits.PrimaryHDU(), *(fits.ImageHDU(x, name=f"CHIP{i}{k}.INT1") for i, flat in enumerate(flats, 1)
                                       for k, x in (("", flat), ("ERR", 0.01 * flat)))]).writeto(f["flat"])
    f["raw"] = [raw(tmp_path / f"{k}.fits", np.full((rows, cols), 900.0), 1) for k in "ab"]
    return f, flats


@pytest.mark.parametrize("detector", [1, 2])
def test_flat_divides_flux_and_errors(script, night, detector):
    f, flat = night[0], night[1][detector - 1]
    call = lambda **k: script["make_fluxlist"](f["data"], f["raw"], f["trace"], f["trace"], f["norm"], detector, 0, **k)[0]  # noqa: E731
    without, with_flat = call(), call(flatname=f["flat"])
    value = flat[without[:, 1].astype(int), without[:, 0].astype(int)]
    good = value > 0
    assert (~good).sum() == 2 and len(with_flat) == good.sum()  # bad flat pixels are left out
    np.testing.assert_allclose(with_flat[:, 3:5], without[good, 3:5] / value[good, None])
    np.testing.assert_allclose(with_flat[:, [0, 1, 2, 5, 6]], without[good][:, [0, 1, 2, 5, 6]])
