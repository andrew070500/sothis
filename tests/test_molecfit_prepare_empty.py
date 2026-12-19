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


def test_overlapping_orders_are_dropped():
    r = load_recipe("cr2res_wave_molecfit_prepare")
    x = np.linspace(0, 1, 50)
    wave = np.array([
        3.381 + 0.026 * x,
        3.6359 + 0.027 * x,   # duplicate of the next one
        3.6359 + 0.027 * x,
        3.6644 + 0.026 * x,   # neighbour, no overlap
    ])
    valid = np.ones_like(wave, dtype=bool)
    valid[2, :10] = False      # fewer valid pixels -> this one goes
    keep = r.non_overlapping_orders(wave, valid)
    assert keep.tolist() == [True, True, False, True]


def test_m4416_like_overlap():
    r = load_recipe("cr2res_wave_molecfit_prepare")
    x = np.linspace(0, 1, 50)
    wave = np.array([4.1138 + 0.023 * x, 4.3565 + 0.0413 * x, 4.3796 + 0.046 * x, 4.4304 + 0.025 * x])
    valid = np.ones_like(wave, dtype=bool)
    valid[2, :30] = False
    assert r.non_overlapping_orders(wave, valid).tolist() == [True, True, False, True]


def test_co2_band_orders():
    r = load_recipe("cr2res_wave_molecfit_prepare")
    x = np.linspace(0, 1, 50)
    wave = np.array([4.1612 + 0.0326 * x, 4.1954 + 0.0313 * x, 4.2283 + 0.0299 * x,
                     4.2589 + 0.029 * x, 4.508 + 0.035 * x])
    assert r.orders_in_band(wave, 4.20, 4.35).tolist() == [False, True, True, True, False]
