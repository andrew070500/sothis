"""Wavelengths of L and M nights checked with the telluric lines (analysis/wavelength_check.py)."""
import json

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from sothis.analysis import wavelength_check as wc
from sothis.analysis.preprocess import preprocess_file

N = 2048


def night(folder, shift, flat=(), pieces=6):
    """Star and telluric model of a night whose wavelengths need ``shift(piece, x)`` km/s; ``flat`` pieces have no lines."""
    rng = np.random.default_rng(3)
    extr = folder / "extr"
    extr.mkdir(parents=True)
    true = np.linspace(4000, 4000 + 40 * pieces, 40000)
    lines = np.zeros_like(true)
    for centre in rng.uniform(true[0], true[-1], 25 * pieces):
        lines += rng.uniform(0.1, 0.6) * np.exp(-0.5 * ((true - centre) / 0.04) ** 2)
    for p in flat:
        lines[(true > 3999 + 40 * p) & (true < 4031 + 40 * p)] = 0
    model = np.exp(-lines)
    chips = {1: [], 2: [], 3: []}
    for p in range(pieces):
        right = np.linspace(4000 + 40 * p, 4030 + 40 * p, N)
        x = np.linspace(-1, 1, N)
        wave = right / (1 + shift(p, x) / wc.C_KMS)
        flux = 1000 * np.interp(right, true, model) * (1 + rng.normal(0, 0.01, N))
        chips[p % 3 + 1] += [fits.Column(f"{p // 3 + 2:02d}_01_WL", "D", array=wave),
                             fits.Column(f"{p // 3 + 2:02d}_01_SPEC", "D", array=flux)]
    fits.HDUList([fits.PrimaryHDU(), *[fits.BinTableHDU.from_columns(c) for c in chips.values()]]).writeto(extr / wc.STAR)
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column("mlambda", "D", array=true / 1000), fits.Column("mtrans", "D", array=model)])]).writeto(extr / wc.MODEL)
    return extr


def status(table):
    return [t["status"] for t in table]


def test_good_night_is_left_alone(tmp_path):
    table = wc.check_night(night(tmp_path, lambda p, x: 2 + 0 * x))
    assert status(table) == ["fine"] * 6 and wc.describe(table) == []
    wave = np.linspace(4000, 4230, 1000)
    assert np.array_equal(wc.corrected(wave, table), wave)


def test_one_wrong_piece(tmp_path):
    table = wc.check_night(night(tmp_path, lambda p, x: (p == 3) * (-40 - 12 * x)))
    assert status(table) == ["fine"] * 3 + ["corrected"] + ["fine"] * 2
    right = np.linspace(4121, 4149, 500)
    x = wc._x(right, 4120, 4150)
    fixed = wc.corrected(right / (1 + (-40 - 12 * x) / wc.C_KMS), table)
    assert np.abs(fixed / right - 1).max() * wc.C_KMS < 2


def test_piece_without_lines(tmp_path):
    one = wc.check_night(night(tmp_path / "a", lambda p, x: (p == 3) * (-40 - 12 * x), flat=(5,)))
    assert status(one)[5] == "unmeasured" and one[5]["coef"] == [0, 0, 0]
    every = wc.check_night(night(tmp_path / "b", lambda p, x: -45 - 12 * x, flat=(5,)))
    assert status(every) == ["corrected"] * 5 + ["predicted"]
    assert every[5]["coef"][:2] == pytest.approx([-45, -12], abs=4)


def test_no_telluric_model(tmp_path):
    extr = night(tmp_path, lambda p, x: 0 * x)
    (extr / wc.MODEL).unlink()
    assert wc.check_night(extr) is None and wc.night_corrections(extr, tmp_path / "c.json") is None


def test_result_is_kept_until_the_reduction_changes(tmp_path, monkeypatch):
    extr, cache = night(tmp_path, lambda p, x: 0 * x), tmp_path / "check.json"
    first = wc.night_corrections(extr, cache)
    assert json.loads(cache.read_text())["pieces"] == first
    monkeypatch.setattr(wc, "check_night", lambda e: ["again"])
    assert wc.night_corrections(extr, cache) == first
    import os
    os.utime(extr / wc.STAR, (1, 1))
    assert wc.night_corrections(extr, cache) == ["again"]


def test_preprocess_changes_only_the_wavelengths(tmp_path):
    folder = tmp_path / "2000-01-01_M4266"
    folder.mkdir()
    rng = np.random.default_rng(1)
    wave = np.linspace(4000, 4030, N)
    dat = folder / "postavg_planet_spectrum_bgsub_nomodel_0.dat"
    pd.DataFrame({"w": wave, "f": rng.normal(0, 1e-4, N), "e": 1e-4, "wok": 1.0}).to_csv(dat, sep=" ", header=False, index=False)
    plain = pd.read_csv(preprocess_file(dat))
    table = [{"lo": 4000.0, "hi": 4030.0, "status": "corrected", "coef": [-50.0, 0.0, 0.0]}]
    done = pd.read_csv(preprocess_file(dat, corrections=table))
    assert np.allclose(done["wavelength"], plain["wavelength"] * (1 - 50 / wc.C_KMS), rtol=1e-12)
    pd.testing.assert_frame_equal(done.drop(columns="wavelength"), plain.drop(columns="wavelength"))


def _star_and_sky(shift, end=2020):
    rng = np.random.default_rng(5)
    wave = np.arange(2000, 2030, 0.008)
    sky_wave = np.arange(1990, 2040, 0.004)
    sky = np.ones(len(sky_wave))
    for centre, depth in zip(rng.uniform(1992, 2038, 120), rng.uniform(0.1, 0.8, 120)):
        sky *= 1 - depth * np.exp(-0.5 * ((sky_wave - centre) / 0.01) ** 2)
    v = np.where(wave < end, shift, 0.0)  # only the start is wrong
    flux = 1000 * np.interp(wave * (1 + v / 299792.458), sky_wave, sky) * rng.normal(1, 0.01, len(wave))
    return np.array([wave, flux]).T, np.array([sky_wave, sky]).T


@pytest.mark.parametrize("shift", [0, 30, -60])
def test_pycrires_star_is_only_checked(tmp_path, shift):
    star, sky = _star_and_sky(shift)
    (tmp_path / "extr" / wc.SKY_MODEL).parent.mkdir(parents=True)
    np.savetxt(tmp_path / "extr" / wc.SKY_MODEL, sky)
    np.savetxt(tmp_path / "star.dat", star)
    table = wc.check_star(star, sky)
    assert [t["status"] for t in table] == ["shifted" if shift else "fine"] * 2 + ["fine"]
    message = wc.pycrires_warning(tmp_path)
    if shift:
        assert abs(table[0]["shift"] - shift) <= 4 and "2 of 3" in message
    else:
        assert message is None


def test_one_shifted_part_gives_no_warning(tmp_path):
    star, sky = _star_and_sky(30, end=2010)
    (tmp_path / "extr" / wc.SKY_MODEL).parent.mkdir(parents=True)
    np.savetxt(tmp_path / "extr" / wc.SKY_MODEL, sky)
    np.savetxt(tmp_path / "star.dat", star)
    assert [t["status"] for t in wc.check_star(star, sky)] == ["shifted", "fine", "fine"]
    assert wc.pycrires_warning(tmp_path) is None


def test_no_star_no_warning(tmp_path):
    assert wc.pycrires_warning(tmp_path) is None
