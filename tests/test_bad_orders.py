"""Orders without light or with far too small errors are left out (analysis/bad_orders.py)."""
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from sothis.analysis.bad_orders import find_bad_orders
from sothis.analysis.preprocess import preprocess_file

N = 1000


def order(i):
    return np.linspace(3000 + 20 * i, 3015 + 20 * i, N)


def night(folder, light, small=(), error=0.05, rows=(-2.0, 2.0)):
    """A star's table with one order per entry of ``light``, and extracted files with errors to match (4x too small in ``small``)."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    columns, spectrum = [], []
    for i, level in enumerate(light):
        flux = level * np.where(np.arange(N) % 10 < 7, 0.3, 1) + rng.normal(0, 0.001, N)  # 70% of it in telluric lines
        noise = np.full(N, error)
        columns += [fits.Column(f"{i + 2:02d}_01_{k}", "D", array=x) for k, x in (("WL", order(i)), ("SPEC", flux), ("ERR", noise))]
        planet = 0.01 * noise / np.clip(flux, 0.01, None) / (4 if i in small else 1)
        spectrum.append(np.c_[order(i), rng.normal(0, planet), planet, planet])
    empty = [fits.Column(f"02_01_{k}", "D", array=[np.nan]) for k in ("WL", "SPEC", "ERR")]
    fits.HDUList([fits.PrimaryHDU(), *(fits.BinTableHDU.from_columns(c) for c in (columns, empty, empty))]).writeto(folder / "star.fits")
    spectrum = np.vstack(spectrum)
    np.savetxt(folder / "postavg_planet_spectrum_bgsub_nomodel_0.dat", spectrum)
    np.savetxt(folder / "postavg_spectra_all_rows_bgsub_nomodel.dat", np.vstack([np.c_[spectrum, np.full(len(spectrum), r)] for r in rows]))
    return folder / "star.fits", sorted(folder.glob("postavg_*.dat"))


def test_dark_orders_and_far_too_small_errors_are_found(tmp_path):
    bad = find_bad_orders(*night(tmp_path / "2025-01-01_M4266", [1, 1.2, 0.01, 0.2, 1, 1], small=[4]))
    assert [(round(a), round(b)) for a, b, _ in bad] == [(3040, 3055), (3080, 3095)]  # the order with 20% of the light stays
    assert "almost no light" in bad[0][2]
    assert "4.0 times smaller" in bad[1][2]


def test_good_night_and_faint_order_with_signal_are_kept(tmp_path):
    assert find_bad_orders(*night(tmp_path / "2025-01-01_M4266", [1, 0.02, 1, 0.5, 1], error=0.001)) == []


def test_they_are_left_out_of_planet_and_all_rows(tmp_path):
    _, files = night(tmp_path / "2025-01-01_M4266", [1, 1, 1, 1, 1])
    bad = [(3060.0, 3075.0, "test")]
    for path in files:
        every = pd.read_csv(preprocess_file(path))
        kept = pd.read_csv(preprocess_file(path, bad_orders=bad))
        dark = every["wavelength"].between(3060, 3075)
        assert dark.any() and not kept["wavelength"].between(3060, 3075).any()
        assert np.array_equal(kept["flux"], every["flux"][~dark])  # nothing else changes
        assert kept["error"].to_numpy() == pytest.approx(every["error"][~dark].to_numpy())
