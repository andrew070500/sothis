"""The likelihood detection map (analysis/likelihood_map.py)."""
import numpy as np
import pandas as pd
import pytest

from sothis.analysis.ccf_map import run_ccf_map
from sothis.analysis.likelihood_map import C_KMS, finish_rows, row_sums

V = np.linspace(-300, 300, 121)


def model_table(rng):
    wave = np.linspace(2990, 3030, 40000)
    lines = sum(np.exp(-0.5 * ((wave - c) / 0.03) ** 2) for c in rng.uniform(2992, 3028, 80))
    return pd.DataFrame({"wavelength": wave, "flux": lines, "stellar_flux": 1.0})


def row(rng, model, strength, velocity=20.0, noisy=False):
    wave = np.linspace(3000, 3020, 3000)
    error = np.full(3000, 0.2)
    if noisy:
        error[1000:2000] = 20.0
    flux = strength * np.interp(wave / (1 + velocity / C_KMS), model["wavelength"], model["flux"]) + rng.normal(0, error)
    spectra = pd.DataFrame({"2025-01-01_L3262_1.wavelength": wave, "2025-01-01_L3262_1.flux": flux})
    return spectra, {"2025-01-01_L3262_1": {"error": pd.Series(error), "wavelength": pd.Series(wave)}}


def test_planet_is_found_at_its_velocity_and_strength():
    rng = np.random.default_rng(3)
    model = model_table(rng)
    for noisy in (False, True):  # very noisy pixels hardly count, so they do not hide the planet
        num, norm = row_sums(*row(rng, model, 0.5, noisy=noisy), model, V)
        best = (num / np.sqrt(norm)).argmax()
        assert abs(V[best] - 20) <= 5
        assert num[best] / norm[best] == pytest.approx(0.5, rel=0.15)


def test_noise_comes_from_the_mirror_row(tmp_path):
    rng = np.random.default_rng(4)
    results = [{"row": r, "status": "ok", "velocity": V, "sums": np.array([rng.normal(0, s, 121), np.ones(121)]),
                "result_path": str(tmp_path / f"{r}.csv")} for r, s in (("-9", 1.0), ("9", 5.0), ("0", 2.0))]
    results.append({"row": "3", "status": "failed"})
    finish_rows(results, {"-9": "9", "9": "-9"}, 70)
    minus, plus, centre = results[:3]
    off = np.abs(V) > 100
    assert minus["noise_sigma"] == pytest.approx(plus["ccf"][off].std())
    assert plus["noise_sigma"] == pytest.approx(minus["ccf"][off].std())
    assert centre["noise_sigma"] == pytest.approx(centre["ccf"][off].std())
    assert np.allclose(plus["snr_curve"], plus["ccf"] / plus["noise_sigma"])


def test_empty_row_and_planet_frame_are_refused(tmp_path):
    rng = np.random.default_rng(5)
    model = model_table(rng)
    spectra, errors = row(rng, model, 0)
    spectra["2025-01-01_L3262_1.flux"] = np.nan
    with pytest.raises(RuntimeError, match="no usable"):
        row_sums(spectra, errors, model, V)
    with pytest.raises(ValueError, match="all_rows_frame"):
        run_ccf_map(tmp_path / "x.parquet", tmp_path / "m.csv", frame="planet", map_weights="likelihood")
