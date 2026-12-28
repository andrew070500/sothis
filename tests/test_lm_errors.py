"""L and M errors: noise of both nod positions, NDIT readouts averaged in a raw frame."""
import ast
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import sothis

SCRIPT = Path(sothis.__file__).parent / "extraction" / "PSF_subtraction_all_rows.py"
G, R = 2.15, 5.99 * 2.15  # gain and read noise of the script


@pytest.fixture
def script():
    # The script imports its helpers by file name, so load only what is needed.
    names = {"noise_image", "number_of_readouts", "GAIN", "RON"}
    body = [n for n in ast.parse(SCRIPT.read_text()).body
            if getattr(n, "name", None) in names or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names)]
    scope = {"np": np, "fits": fits}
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
