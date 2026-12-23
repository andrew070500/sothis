"""Subtracting the star's leftover lines (analysis/star_lines.py) and its switch in preprocess."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pybaselines")
from sothis.analysis.preprocess import preprocess_file, preprocess_spectrum
from sothis.analysis.star_lines import C_KMS, pieces, star_templates, subtract_from_row


def lines(wave, centres, width=0.02):
    return sum(np.exp(-0.5 * ((wave - c) / width) ** 2) for c in centres)


@pytest.fixture
def scene():
    rng = np.random.default_rng(1)
    wave = np.r_[np.linspace(3000, 3014, 2000), np.linspace(3020, 3034, 2000)]
    centres = np.r_[rng.uniform(3000, 3014, 25), rng.uniform(3020, 3034, 25)]
    star = 1000 * (1 - 0.5 * np.clip(lines(wave, centres), 0, 1.5))
    planet = 2e-4 * lines(wave, np.r_[rng.uniform(3000, 3014, 25), rng.uniform(3020, 3034, 25)])
    noise = rng.normal(0, 5e-5, len(wave))
    return wave, centres, star, planet, noise, np.full(len(wave), 5e-5)


def test_pieces_split_at_gaps(scene):
    assert pieces(scene[0]) == [(0, 2000), (2000, 4000)]
    assert pieces(np.array([])) == []


def test_star_residual_goes_and_planet_stays(scene):
    wave, _, star, planet, noise, error = scene
    templates = star_templates(wave, star, wave)
    shifted = np.interp(wave * (1 + 0.5 / C_KMS), wave, star) / 1000 - 1  # lines shifted by 0.5 km/s
    residual = 3e-3 * (star / 1000 - 1) + 2e-2 * (shifted - (star / 1000 - 1))
    clean = subtract_from_row(wave, planet + noise + residual, error, templates)
    left = clean - planet - noise
    assert left.std() < 0.1 * residual.std()
    alone = subtract_from_row(wave, planet, error, templates)
    assert np.dot(alone, planet) / np.dot(planet, planet) > 0.85


def test_nan_and_short_pieces_are_left_alone(scene):
    wave, _, star, planet, noise, error = scene
    templates = star_templates(wave, star, wave)
    flux = planet + noise
    flux[10] = np.nan
    out = subtract_from_row(wave, flux, error, templates)
    assert np.isnan(out[10]) and np.isfinite(np.delete(out, 10)).all()
    assert np.array_equal(subtract_from_row(wave[:200], flux[20:220], error[:200], templates[:, :200]), flux[20:220])


def test_preprocess_is_unchanged_without_the_option(scene, tmp_path):
    from astropy.io import fits

    wave, _, star, planet, noise, error = scene
    table = pd.DataFrame({"wavelength": np.tile(wave, 2), "flux": np.r_[planet + noise, noise + 3e-3 * (star / 1000 - 1)],
                          "error": np.tile(error, 2), "wok": 1.0, "rho_px": np.repeat([9.0, -9.0], len(wave))})
    folder = tmp_path / "2025-01-01_L3262"
    folder.mkdir()
    dat = folder / "postavg_spectra_all_rows_bgsub_nomodel.dat"
    table.to_csv(dat, sep=" ", header=False, index=False)
    plain = pd.read_csv(preprocess_file(dat))
    pd.testing.assert_frame_equal(plain, preprocess_spectrum(table, True).reset_index(drop=True), check_exact=False)
    with pytest.raises(FileNotFoundError):
        preprocess_file(dat, star_folder=tmp_path / "stars", subtract_star=True)
    stars = tmp_path / "stars" / folder.name
    stars.mkdir(parents=True)
    hdus = [fits.PrimaryHDU()]
    for part in np.array_split(np.c_[wave, star], 3):
        hdus.append(fits.BinTableHDU.from_columns([fits.Column("01_01_WL", "D", array=part[:, 0]),
                                                   fits.Column("01_01_SPEC", "D", array=part[:, 1])]))
    fits.HDUList(hdus).writeto(stars / "star.fits")
    done = pd.read_csv(preprocess_file(dat, star_folder=tmp_path / "stars", subtract_star=True))
    assert np.array_equal(done["wavelength"], plain["wavelength"])
    row = done["rho_px"] == -9
    shape = np.interp(plain.loc[row, "wavelength"], wave, star / 1000 - 1)
    shape = shape - shape.mean()  # how much of the star's lines is in the row, before and after
    before, after = (abs(np.dot(shape, f.loc[row, "flux"])) for f in (plain, done))
    assert after < 0.2 * before
