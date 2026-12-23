"""Weights of the observations in the all-rows detection map (``ccf_options: map_weights``)."""
import numpy as np
import pytest
import yaml

from sothis.analysis.ccf_map import combine_settings_equally, run_ccf_map
from sothis.config import Config, ConfigError

V = np.linspace(-300, 300, 601)


def rows(tmp_path, peak=5.0):
    """Two observations, five rows; only row 1 of the first observation has a signal; the second is 10 x noisier."""
    rng = np.random.default_rng(0)
    out = []
    ccfs = {r: {"a": rng.normal(0, 1, 601), "b": rng.normal(0, 10, 601)} for r in (-2, -1, 0, 1, 2)}
    ccfs[1]["a"] = ccfs[1]["a"] + peak * np.exp(-0.5 * (V / 10) ** 2)
    for r, c in ccfs.items():
        out.append({"row": str(r), "status": "ok", "velocity": V, "setting_ccfs": c, "anti_setting_ccfs": ccfs[-r],
                    "result_path": str(tmp_path / f"ccf_row_{r}.csv")})
    return out


def test_every_observation_counts_equally_in_every_row(tmp_path):
    res = rows(tmp_path)
    w = combine_settings_equally(res, True)
    assert sum(w.values()) == pytest.approx(1)
    assert w["a"] / w["b"] == pytest.approx(10, rel=0.1)  # 1 / noise
    for r in res:
        assert np.allclose(r["ccf"], w["a"] * r["setting_ccfs"]["a"] + w["b"] * r["setting_ccfs"]["b"])
        assert np.allclose(r["snr_curve"], r["ccf"] / r["noise_sigma"])
    # a signal in one row does not change the weights
    assert combine_settings_equally(rows(tmp_path, peak=500.0), True)["a"] == pytest.approx(w["a"], rel=0.01)


def test_failed_row_and_single_observation_are_left_alone(tmp_path):
    res = rows(tmp_path)
    res[0] = {"row": "-2", "status": "failed"}
    assert combine_settings_equally(res, True)
    assert res[0] == {"row": "-2", "status": "failed"}
    one = {"row": "1", "status": "ok", "velocity": V, "setting_ccfs": {}, "anti_setting_ccfs": {}, "ccf": V}
    assert combine_settings_equally([one], True) == {} and one["ccf"] is V


def test_unknown_weights_are_refused(tmp_path):
    with pytest.raises(ValueError, match="map_weights"):
        run_ccf_map(tmp_path / "x.parquet", tmp_path / "m.csv", map_weights="b")


def test_config_option(tmp_path):
    def load(**analyse):
        p = tmp_path / "t.yaml"
        p.write_text(yaml.safe_dump({"target": {"name": "bet Pic", "planets": ["b"]}, "project": str(tmp_path / "proj"),
                                     "observations": [{"name": "2022-04-05_M4368"}], "analyse": analyse}))
        return Config.load(p).analyse
    assert load().subtract_star_lines is False
    assert load(subtract_star_lines=True, ccf_options={"map_weights": "snr"}).ccf_options["map_weights"] == "snr"
    with pytest.raises(ConfigError, match="map_weights"):
        load(ccf_options={"map_weights": "b"})


def test_sensitivity_weights_favour_the_observation_that_responds_most(tmp_path):
    res = rows(tmp_path)
    for r in res:
        r["response"] = {"a": 0.2, "b": 4.0}
    w = combine_settings_equally(res, True, sensitivity=True)
    assert w["b"] / w["a"] == pytest.approx(4.0 / 0.2 / 10 ** 2, rel=0.2)  # response / noise^2
    for r in res:
        assert np.allclose(r["ccf"], w["a"] * r["setting_ccfs"]["a"] + w["b"] * r["setting_ccfs"]["b"])
        r["response"] = {"a": -1.0, "b": 0.0}
    with pytest.raises(RuntimeError, match="fake planet"):
        combine_settings_equally(res, True, sensitivity=True)
