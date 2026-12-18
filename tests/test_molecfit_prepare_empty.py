"""An order with no valid pixels must not crash cr2res_wave_molecfit_prepare."""
import numpy as np

from sothis.adapters.crires_lm.pyrecipe import load_recipe


def _data():
    flux = np.random.default_rng(1).uniform(0.5, 1.0, (3, 100))
    flux[1] = np.nan
    err = np.full_like(flux, 0.01)
    return np.ones_like(flux), flux, err


def test_star_normalisation_with_empty_order():
    r = load_recipe("cr2res_wave_molecfit_prepare")
    wave, flux, err = _data()
    flux, err = r.normalize_spectrum_star(wave, flux, err)
    assert np.isfinite(flux).all()
    assert (err[1] == 0).all()


def test_sky_normalisation_with_empty_order():
    r = load_recipe("cr2res_wave_molecfit_prepare")
    wave, flux, err = _data()
    flux, err = r.normalize_spectrum_sky(wave, flux, err)
    assert np.isfinite(flux).all()
    assert (err[1] == 0).all()
