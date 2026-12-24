"""K band: the error is the scatter between the exposures, without a fixed lower limit."""
import numpy as np
import pandas as pd
import pytest

from sothis.adapters.pycrires import worker
from sothis.analysis import ccf_map  # noqa: F401  (puts the scripts folder on the path)
from sothis.analysis.preprocess import read_extracted
from weighted_ccf_refactored import compute_ccfs, compute_errors


def table(label, flux, **errors):
    wave = np.linspace(2100, 2110, len(flux))
    return pd.DataFrame({f"{label}.wavelength": wave, f"{label}.flux": flux, f"{label}.flux.no_baseline": flux,
                         **{f"{label}.{k}": v for k, v in errors.items()}})


def test_scatter_is_used_with_a_floor():
    scatter = np.full(300, 1e-6)
    scatter[100] = 1e-9  # tiny by chance
    scatter[200] = 1e-4  # a noisy pixel stays noisy
    k, l = "2025-09-30_K2148_1", "2025-09-28_L3302_1"
    spectra = pd.concat([table(n, np.zeros(300), error=np.full(300, 3e-4), additional_error=scatter) for n in (k, l)], axis=1)
    errors = compute_errors(spectra, [k, l])
    assert errors[k]["error"][100] == pytest.approx(0.5e-6)
    assert errors[k]["error"][50] == pytest.approx(1e-6) and errors[k]["error"][200] == pytest.approx(1e-4)
    assert (errors[l]["error"] == 3e-4).all()
    old = spectra.assign(**{f"{k}.additional_error": np.nan})  # older all-rows file merged with a planet file's columns
    assert (compute_errors(old, [k])[k]["error"] == 3e-4).all()


def test_small_k_errors_are_kept():
    rng = np.random.default_rng(1)
    label = "2025-09-30_K2148_1"
    wave = np.linspace(2100, 2110, 3000)
    lines = sum(np.exp(-0.5 * ((wave - c) / 0.03) ** 2) for c in rng.uniform(2101, 2109, 30))
    model = pd.DataFrame({"wavelength": wave, "contrast.no_baseline": lines, "weight.mask": 1.0, "weight.smooth": 1.0})
    v = np.arange(-100, 101, 2.0)

    def ccf(error):
        spectra = table(label, 1e-6 * (lines + rng.normal(0, 0.01, 3000)), error=np.full(3000, error))
        return compute_ccfs(spectra, compute_errors(spectra, [label]), [label], {label: model.copy()}, v, True)[f"{label}.ccfs"]
    small, large = ccf(1e-7), ccf(1e-3)
    assert np.isfinite(small).all() and v[np.argmax(small)] == 0
    assert np.allclose(small, large, atol=0.02)  # the size of the errors does not matter, only their ratios


def test_all_rows_file_holds_the_scatter(tmp_path):
    from astropy.io import fits

    rng = np.random.default_rng(2)
    n_rows, n_pix = 21, 200
    flux = rng.normal(0, 1, (4, 1, 1, n_rows, n_pix)) + 5
    (tmp_path / "remove_systematics").mkdir()
    for i, f in enumerate(flux):
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(f, name="SPEC"), fits.ImageHDU(np.ones_like(f), name="ERR")]).writeto(
            tmp_path / "remove_systematics" / f"spectra_nod_A_{i:03d}.fits")
    psf = np.array([0, 0, 1.0, 0, 0])  # only the central row counts
    star = {"wave": np.linspace(2100, 2110, n_pix), "order": np.arange(n_pix), "spec": np.full(n_pix, 2.0), "chunk": 100,
            "rows": np.arange(-2, 3), "half": 2, "psfs": [lambda r: psf, lambda r: psf]}
    worker.write_all_rows({"o": {"nod": "A", "restore_row_scale": False}, "star": {"A": star}, "product": tmp_path, "outdir": tmp_path})
    spectrum, all_rows = read_extracted(tmp_path / worker.ALL_ROWS_FILE)
    assert all_rows and list(spectrum.columns) == ["wavelength", "flux", "error", "wok", "rho_px", "additional_error"]
    row = spectrum[spectrum["rho_px"] == 3]  # rho = centre - row
    exposures = flux[:, 0, 0, 10 - 3]
    assert np.allclose(row["flux"], exposures.mean(0) / 2)
    assert np.allclose(row["additional_error"], exposures.std(0) / np.sqrt(5) / 2, rtol=1e-5)
