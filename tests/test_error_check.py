"""Errors against the real scatter of the flux."""
import logging

import numpy as np
import pandas as pd
import pytest

from sothis import config
from sothis.analysis.error_check import error_factors
from sothis.analysis.preprocess import preprocess_file


def write(tmp_path, night, real, given, extra=None):
    rng = np.random.default_rng(3)
    wave = np.arange(3400, 3440, 0.01)
    size = rng.uniform(0.5, 1.5, len(wave))
    table = [wave, 5 + np.sin(wave / 5) + rng.normal(0, real, len(wave)) * size, given * size, np.zeros(len(wave))]
    if extra:
        table.append(extra * size)
    folder = tmp_path / night
    folder.mkdir()
    path = folder / "postavg_planet_spectrum_bgsub_nomodel_0.dat"
    np.savetxt(path, np.array(table).T, fmt="%.6e")
    return path


@pytest.mark.parametrize("given, factor", [(0.1, 2.0), (0.2, 1.0), (0.6, 1 / 3)])
def test_factor_warning_and_rescaling(tmp_path, caplog, given, factor):
    path = write(tmp_path, "2000-01-01_L3262", 0.2, given)
    with caplog.at_level(logging.WARNING, logger="sothis"):
        plain = pd.read_csv(preprocess_file(path))
    assert error_factors(plain)["error"] == pytest.approx(factor, rel=0.1)
    assert ("times as much as its errors" in caplog.text) == (factor != 1.0)
    scaled = pd.read_csv(preprocess_file(path, scatter_errors=True))
    assert error_factors(scaled)["error"] == pytest.approx(1, abs=0.01)
    ratio = scaled["error"] / plain["error"]
    assert np.ptp(ratio) < 1e-6 * ratio.mean()  # one factor for all pixels
    assert np.allclose(scaled["flux.no_baseline"], plain["flux.no_baseline"])


def test_k_uses_the_scatter_between_exposures(tmp_path, caplog):
    path = write(tmp_path, "2000-01-01_K2166", 0.2, given=0.02, extra=0.2)
    with caplog.at_level(logging.WARNING, logger="sothis"):
        preprocess_file(path)
    assert "times as much" not in caplog.text


def test_wrong_option(tmp_path):
    (tmp_path / "c.yaml").write_text("analyse: {errors: smallest}\n")
    with pytest.raises(config.ConfigError):
        config.Config.load(tmp_path / "c.yaml")
