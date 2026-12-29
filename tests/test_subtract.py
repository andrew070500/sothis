"""analyse.subtract: solved factor per night, configuration forms, files and CCF jobs."""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tqdm")
from sothis.analysis import subtract as S  # noqa: E402
import weighted_ccf_refactored as W  # noqa: E402  (importable once sothis.analysis.subtract is loaded)
from sothis.config import Config, ConfigError  # noqa: E402
from sothis.stages import analyse  # noqa: E402

V = np.linspace(-300, 300, 601)


@pytest.fixture(autouse=True)
def fixed_velocity(monkeypatch):
    """No catalogue look-up: the planet moves at +10 km/s on every date."""
    class Fixed:
        @staticmethod
        def get(planet, date):
            return {"vrad_planet": 10.0, "vrad_planet_amplitude": 12.0}
    monkeypatch.setattr(W, "Velocity", Fixed)


def template(seed):
    """A model table with random absorption lines (stellar flux 1)."""
    rng = np.random.default_rng(seed)
    wave = np.arange(1490, 1660, 0.004)
    depth = np.zeros(len(wave))
    for centre, d in zip(rng.uniform(1492, 1658, 250), rng.uniform(0.1, 1, 250)):
        depth -= d * np.exp(-0.5 * ((wave - centre) / 0.03) ** 2)
    return pd.DataFrame({"wavelength": wave, "flux": 5 + depth, "flux.no_baseline": depth,
                         "stellar_flux": 1.0, "stellar_flux.baseline": 1.0,
                         "weight": 1.0, "weight.mask": (depth < -0.05).astype(float), "weight.smooth": 1.0})


def night_table(parts, seed, setting="2024-10-23_H1567", noise=0.3):
    """Merged table of one night: sum of factor x template, noise, 3 chunks."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, (lo, hi) in enumerate([(1500, 1545), (1550, 1595), (1600, 1645)]):
        wave = np.arange(lo, hi, 0.01)
        flux = rng.normal(0, noise, len(wave))
        for a, m in parts:
            flux += a * np.interp(wave, m["wavelength"], m["flux.no_baseline"])
        for k, v in {"wavelength": wave, "flux": flux, "flux.no_baseline": flux,
                     "error": np.full(len(wave), noise)}.items():
            out[f"{setting}_{i}.{k}"] = v
    return pd.DataFrame(out)


@pytest.mark.parametrize("setting, scale", [("2024-10-23_H1567", 1), ("2022-12-23_L3262", 1), ("2021-11-11_K2166", 1),
                                            ("2021-11-11_K2166", 2e-5), ("2022-12-23_L3262", 2e-5)])
def test_night_ccf_is_the_pipeline_ccf(setting, scale):
    """Also with errors of a few 1e-6, where L and M have a lower limit and K has none."""
    h2o = template(1)
    data = night_table([(2.0, h2o)], 3, setting)
    rng = np.random.default_rng(5)
    for lab in [c[:-5] for c in data if c.endswith(".flux")]:
        data[f"{lab}.error"] *= scale * rng.uniform(0.2, 2, len(data))
        if "K" in setting:
            data[f"{lab}.additional_error"] = data[f"{lab}.error"] * rng.uniform(0.001, 2, len(data))
    labels = [c[:-5] for c in data if c.endswith(".flux")]
    with contextlib.redirect_stdout(io.StringIO()):
        errors, models = W.compute_errors(data, labels), W.contrast_models(h2o, labels, "bet Pic b")
        ref = W.compute_ccfs(data.copy(), errors, labels, models, V, True)
        fast = S.NightCCF(data, errors, labels, [models], 0, V)
    w = np.array([ref[f"{lab}.weight"] for lab in labels])
    expected = sum(x * ref[f"{lab}.ccfs"] for x, lab in zip(w, labels)) / w.sum()
    expected = expected - fast.poly @ (fast.fit @ expected[fast.wings])
    assert np.allclose(fast([0.0]), expected, atol=1e-9)


def test_factor_is_recovered_and_input_untouched():
    h2o, ch4 = template(1), template(2)
    data, anti = night_table([(2.0, h2o), (0.5, ch4)], 3), night_table([], 4)
    before = data.copy()
    out, table, curves = S.subtract_templates(data, anti, {"H2O_1e-4": h2o}, "bet Pic b")
    row = table.iloc[0]
    assert (row.night, row.status, row.flag) == ("2024-10-23_H1567", "solved", "")
    assert row.factor == pytest.approx(2.0, rel=0.05)
    assert row.snr_before > 20 and abs(row.snr_after_at_0) < 1e-3
    pd.testing.assert_frame_equal(data, before)
    # the other molecule survives
    _, t2, _ = S.subtract_templates(out, anti, {"CH4_1e-4": ch4}, "bet Pic b")
    assert t2.iloc[0].factor == pytest.approx(0.5, rel=0.1)
    assert list(curves) == [("2024-10-23_H1567", "H2O_1e-4")]


def test_solved_when_one_chunk_pulls_the_first_guess_below_zero():
    """One chunk with large values of the wrong sign: the CCF is still positive at 0 km/s and has a zero."""
    h2o = template(1)
    data = night_table([(2.0, h2o)], 3)
    wave = data["2024-10-23_H1567_0.wavelength"]
    data["2024-10-23_H1567_0.flux"] -= 20 * np.interp(wave, h2o["wavelength"], h2o["flux.no_baseline"])
    _, table, _ = S.subtract_templates(data, night_table([], 7), {"H2O": h2o}, "bet Pic b", velocities=V)
    row = table.iloc[0]
    assert row["status"] == "solved" and row["factor"] > 0
    assert abs(row["snr_after_at_0"]) < 0.01


def test_two_templates_together():
    h2o, co = template(1), template(2)
    data, anti = night_table([(2.0, h2o), (1.0, co)], 3), night_table([], 4)
    _, table, _ = S.subtract_templates(data, anti, {"H2O": h2o, "CO": co}, "bet Pic b")
    assert table.factor.tolist() == pytest.approx([2.0, 1.0], rel=0.05)
    assert table.snr_after_at_0.abs().max() < 1e-2


def test_undetected_unselected_and_fixed_nights():
    h2o = template(1)
    data = pd.concat([night_table([(2.0, h2o)], 3), night_table([], 5, "2024-10-24_H1567"),
                      night_table([(2.0, h2o)], 6, "2024-10-25_H1567")], axis=1)
    anti = pd.concat([night_table([], 7), night_table([], 8, "2024-10-24_H1567"),
                      night_table([], 9, "2024-10-25_H1567")], axis=1)
    out, table, _ = S.subtract_templates(data, anti, {"H2O": h2o}, "bet Pic b",
                                         nights=["2024-10-23_H1567", "2024-10-24_H1567"],
                                         factors={"2024-10-23_H1567": 1.5})
    assert dict(zip(table.night, table.status)) == {"2024-10-23_H1567": "fixed", "2024-10-24_H1567": "not detected"}
    assert table.factor.tolist() == [1.5, 0.0]
    for night, same in (("2024-10-23", False), ("2024-10-24", True), ("2024-10-25", True)):
        col = f"{night}_H1567_0.flux"
        assert out[col].equals(data[col]) is same
    with pytest.raises(ValueError, match="not subtracted"):
        S.subtract_templates(data, anti, {"H2O": h2o}, "bet Pic b", factors={"2020-01-01_H1567": 1.0})


# -- configuration and the analyse stage -------------------------------------

def _cfg(tmp_path, subtract, models=("H2O", "CH4")):
    files = []
    for s in models:
        f = tmp_path / f"prt-flux_wl-1nm-2nm_species-{s}_vmr-1.00e-04_temp-1_planet-b.csv"
        f.write_text("a\n1\n")
        files.append(str(f))
    return Config.from_dict({"target": {"name": "bet Pic", "planets": ["b"]}, "project": str(tmp_path / "p"),
                             "extract": {"extraction": "planets"},
                             "observations": [{"name": "2024-10-23_H1567"}, {"name": "2022-04-05_M4368"}],
                             "analyse": {"models": files, "subtract": subtract}}, base=tmp_path)


@pytest.mark.parametrize("value", ["H2O", ["H2O"], {"models": "H2O"}, {"models": ["H2O"], "nights": "H"}])
def test_config_forms(tmp_path, value):
    sub = _cfg(tmp_path, value).analyse.subtract
    assert sub.models == ["H2O"] and sub.min_snr == 5
    assert sub.nights == (["H"] if isinstance(value, dict) and "nights" in value else [])


@pytest.mark.parametrize("value", [{"models": []}, {"model": "H2O"}, {"models": ["H2O"], "factors": [1]},
                                   {"models": ["H2O", "CO"], "factors": {"2024-10-23_H1567": 1}}, 3])
def test_config_errors(tmp_path, value):
    with pytest.raises(ConfigError, match="subtract"):
        _cfg(tmp_path, value)


def test_no_subtract_keeps_the_old_jobs(tmp_path):
    an = analyse.Analysis(_cfg(tmp_path, None))
    jobs = an._planet_ccfs("postavg_planet_spectrum_bgsub_nomodel_0.dat", "bet Pic b", False)
    assert [(k, d.name) for k, _, d in jobs] == [
        ("plain", "postavg_planet_spectrum_bgsub_nomodel_0_H2O_1.00e-04.ccf"),
        ("plain", "postavg_planet_spectrum_bgsub_nomodel_0_CH4_1.00e-04.ccf")]


def test_ccf_jobs_and_files(tmp_path, monkeypatch):
    # CH4 listed first: H2O must still run first, it writes the reference weights
    an = analyse.Analysis(_cfg(tmp_path, {"models": ["H2O"], "nights": ["H"]}, models=("CH4", "H2O")))
    name = "postavg_planet_spectrum_bgsub_nomodel_0.dat"
    stem = Path(name).stem
    jobs = an._planet_ccfs(name, "bet Pic b", False)
    assert [(k, d.name.removeprefix(stem)) for k, _, d in jobs] == [
        ("plain", "_H2O_1.00e-04.ccf"), ("minus", "_minus-H2O_CH4_1.00e-04.ccf"),
        ("check", "_minus-H2O_H2O_1.00e-04.ccf")]

    monkeypatch.setattr(an, "_common_names", lambda: [analyse.anti_name(name), name])
    for n in (name, analyse.anti_name(name)):
        an.merged(n, ".csv").parent.mkdir(parents=True, exist_ok=True)
        an.merged(n, ".csv").write_text("a\n1\n")
    seen = []

    def fake_subtract(spectra, anti, templates, planet, **kw):
        seen.append((list(templates), kw["nights"]))
        table = pd.DataFrame([{"night": "2024-10-23_H1567", "template": "H2O", "status": "solved", "factor": 2.0,
                               "snr_before": 50.0, "snr_after_at_0": 0.0, "residual_snr": 7.0,
                               "residual_velocity": 20.0, "flag": "too much left"}])
        return spectra * 2, table, {("2024-10-23_H1567", "H2O"): (V, V * 0, V * 0)}
    monkeypatch.setattr(S, "subtract_templates", fake_subtract)
    an.subtract(False)
    an.subtract(False)  # up to date: not redone
    assert seen == [(["H2O_1.00e-04"], ["2024-10-23_H1567"])]
    minus = an.spectra / "minus-H2O" / an.merged(name, ".csv").name
    assert minus.read_text().split() == ["a", "2"]
    assert an.merged(name, ".csv").read_text() == "a\n1\n"
    assert (an.plots / f"{stem}_minus-H2O.png").is_file()
    assert "too much left" in (an.results / f"{stem}_minus-H2O.csv").read_text()

    calls = []

    def fake_script(script, *args, what=None):
        a = dict(x[2:].split("=", 1) for x in args)
        f = Path(a["f"])
        weights = f.parent / "weights" / "w_dict_ref_H2O.csv"
        calls.append((str(f.parent.relative_to(an.spectra)), analyse.model_tag(Path(a["model"])), a.get("subtract"),
                      weights.read_text() if weights.exists() else None))
        assert f.is_file() and f.with_name(analyse.anti_name(f.name)).is_file()
        f.with_suffix(".ccf").write_text("velocity,ccf,anti_ccf\n")
        if a.get("subtract"):
            f.with_name(f.stem + "_subtracted.csv").write_text("x")
        else:
            (f.parent / "weights").mkdir(exist_ok=True)
            (f.parent / "weights" / f"w_dict_{analyse.model_tag(Path(a['model']))}.csv").write_text("plain weights")
    monkeypatch.setattr(an, "_script", fake_script)
    an.ccf(False)
    assert an.failures == []
    assert calls == [(".", "H2O_1.00e-04", None, None),
                     ("minus-H2O", "CH4_1.00e-04", None, "plain weights"),
                     ("minus-H2O/check-H2O_1.00e-04", "H2O_1.00e-04", "0,0", "plain weights")]
    assert all(d.is_file() for _, _, d in jobs)
    assert not list(an.spectra.rglob("*_subtracted.csv"))
    assert an._current_ccfs() == {d.name for _, _, d in jobs}


def test_ambiguous_or_unknown_names(tmp_path):
    an = analyse.Analysis(_cfg(tmp_path, ["CO"]))
    assert an._templates("bet Pic b") == []
    cfg = _cfg(tmp_path, ["H2O"])
    second = tmp_path / "prt-flux_wl-1nm-2nm_species-H2O_vmr-1.00e-03_temp-1_planet-b.csv"
    second.touch()
    cfg.analyse.models.append(type(cfg.analyse.models[0])(file=second))
    with pytest.raises(Exception, match="give the csv"):
        analyse.Analysis(cfg)._templates("bet Pic b")
    cfg.analyse.subtract.models = [second]
    assert analyse.Analysis(cfg)._templates("bet Pic b") == [second]
