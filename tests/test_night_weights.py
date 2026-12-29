"""Planet CCF: equal night weights and the larger of the two noise estimates."""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tqdm")
from test_subtract import fixed_velocity, night_table, template  # noqa: E402,F401
import weighted_ccf_refactored as W  # noqa: E402
from sothis.config import Config, ConfigError  # noqa: E402

V = np.linspace(-300, 300, 151)  # coarse, to be quick
ZERO = 75  # index of 0 km/s
NIGHTS = [f"2000-01-0{i}_H1567" for i in (1, 2, 3)]


def tables(model, factors, seed):
    return pd.concat([night_table([(f, model)], seed + i, n) for i, (n, f) in enumerate(zip(NIGHTS, factors))], axis=1)


def ccf(planet, other, model, species=("H2O",), name="x", **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return W.run_weighted_ccf(planet.copy(), model.copy(), planet=name, species=list(species), vmr="1", model_path="m",
                                  exotic_mol=not {"H2O", "CO"} & set(species), rv_min=0, velocities=V, subtract=[],
                                  anti_spectra=other.copy(), **kw)


def test_equal_weights_are_the_mean_of_the_nights():
    model = template(1)
    planet, other = tables(model, (0.3, 0.3, 0.3), 10), tables(model, (0, 0, 0), 20)
    total = ccf(planet, other, model, night_weights="equal", noise="largest")
    new = total["ccf_df"]
    wings = np.abs(V) > W.peak_kms + 30
    assert new["noise"].iloc[0] >= new["anti_ccf"][wings].std() * 0.999
    assert total["ccf_snr"] == pytest.approx(new["ccf"][np.abs(V) <= W.peak_kms].max() / new["noise"].iloc[0])
    assert abs(V[new["ccf"].to_numpy().argmax()]) <= 4 and total["ccf_snr"] > 5
    # the older code path, with the same weights, gives the same curve
    old = ccf(planet, other, model, night_weights="equal", noise="anti")["ccf_df"]
    assert np.allclose(new["ccf"], old["ccf"], atol=1e-6 * new["ccf"].max())
    assert np.allclose(new["anti_ccf"], old["anti_ccf"], atol=1e-6 * new["ccf"].max())


def test_equal_weights_keep_the_night_with_a_negative_peak():
    model = template(2)
    planet, other = tables(model, (0.3, 0.3, -0.3), 30), tables(model, (0, 0, 0), 40)
    peak = {w: ccf(planet, other, model, night_weights=w, noise="anti")["ccf_df"]["ccf"][ZERO] for w in ("equal", "snr")}
    three = ccf(tables(model, (0.3, 0.3, 0.3), 30), other, model, night_weights="equal", noise="anti")["ccf_df"]["ccf"][ZERO]
    assert peak["equal"] == pytest.approx(three / 3, rel=0.2)


def test_other_species_get_the_real_other_side():
    model = template(3)
    planet, other = tables(model, (0.3,) * 3, 50), tables(model, (0.2,) * 3, 60)
    keys = [f"{n}.{k}" for n in NIGHTS for k in ("snr", "correction_factor")]
    reference = pd.DataFrame({"value": 1.0}, index=keys)
    out = ccf(planet, other, model, species=("CH4",), reference_weights=reference, night_weights="equal", noise="largest")
    assert out["anti_ccf_snr"] > 5  # what is on the other side is shown, not hidden
    assert {"velocity", "ccf", "anti_ccf", "auto_ccf", "noise"} <= set(out["ccf_df"])


@pytest.mark.parametrize("name, species, expected", [
    ("bet Pic b", ["H2O"], "other side"), ("beta Pic b", ["CO"], "other side"), ("bet Pic b", ["H2O", "CO"], "other side"),
    ("bet Pic b", ["NH3"], "largest"), ("bet Pic b", ["13CO"], "largest"), ("bet Pic b", ["H2O", "NH3"], "largest"),
    ("bet Pic c", ["H2O"], "largest"), ("bet Pic d", ["CO"], "largest"), ("x", ["H2O"], "largest")])
def test_where_the_noise_comes_from(name, species, expected):
    assert W.noise_choice("auto", name, species) == expected
    assert W.noise_choice("largest", name, species) == "largest" and W.noise_choice("anti", name, species) == "anti"


@pytest.mark.parametrize("name, wings_count", [("bet Pic b", False), ("bet Pic c", True)])
def test_auto_noise(name, wings_count):
    model = template(1)
    planet, other = tables(model, (0.3,) * 3, 10), tables(model, (0,) * 3, 20) * 1.0
    wings = np.abs(V) > W.peak_kms + 30
    out = {n: ccf(planet, other, model, name=name, night_weights="equal", noise=n)["ccf_df"] for n in ("auto", "largest")}
    same = out["largest"]["noise"].iloc[0]
    other_side = np.std(out["auto"]["anti_ccf"][wings].to_numpy())
    assert out["auto"]["noise"].iloc[0] == pytest.approx(same if wings_count else other_side)
    assert np.allclose(out["auto"]["ccf"], out["largest"]["ccf"])


def test_cleaned_wings():
    rng = np.random.default_rng(1)
    v = np.linspace(-300, 300, 601)
    wings = np.abs(v) > 100
    auto = np.exp(-0.5 * (v / 15) ** 2) + 0.3 * np.exp(-0.5 * ((np.abs(v) - 180) / 15) ** 2)
    noise = rng.normal(0, 0.05, len(v))
    sigma, scale = W.largest_noise(2 * auto + noise, None, auto, v, wings)
    assert scale == pytest.approx(2, abs=0.05) and sigma == pytest.approx(0.05, rel=0.2)
    assert W.largest_noise(2 * auto + noise, 4 * noise, auto, v, wings)[0] == pytest.approx(0.2, rel=0.2)


@pytest.mark.parametrize("option", [{"night_weights": "best"}, {"noise": "smallest"}])
def test_wrong_option(option, tmp_path):
    import yaml

    from sothis import config
    with pytest.raises(ConfigError):
        config._analyse_section({"ccf_options": option}, tmp_path) if hasattr(config, "_analyse_section") else \
            Config.load(_write(tmp_path, yaml.safe_dump({"analyse": {"ccf_options": option}})))


def _write(folder, text):
    (folder / "c.yaml").write_text(text)
    return folder / "c.yaml"


def printed(capsys, monkeypatch, species, **kw):
    """What run_weighted_ccf prints, without the progress counters."""
    model = template(4)
    planet, other = tables(model, (0.3,) * 3, 70), tables(model, (0,) * 3, 80)
    monkeypatch.setattr(W, "cross_correlate", lambda chunk, model, v, **_: np.exp(-((v / 20) ** 2)) + 0.01 * np.sin(v))
    reference = pd.DataFrame({"value": 1.0}, index=[f"{n}.{k}" for n in NIGHTS for k in ("snr", "correction_factor")])
    W.run_weighted_ccf(planet, model, planet="x", species=[species], vmr="1", model_path="m",
                       exotic_mol=species == "CH4", rv_min=0, velocities=V, anti_spectra=other,
                       reference_weights=reference, night_weights="equal", **kw)
    lines = [line.split("\r")[-1] for line in capsys.readouterr().out.split("\n")]
    return [line.split("Computing the ")[1] for line in lines if "Computing the " in line], lines


def test_every_pass_says_what_it_works_on(capsys, monkeypatch):
    passes, _ = printed(capsys, monkeypatch, "H2O", noise="largest")
    assert passes == ["errors (planet side)...", "CCFs (planet side)...", "errors (other side of the star)...",
                      "CCFs (other side of the star)...", "CCFs (model with itself, for its side peaks)...", "weights..."]
    for noise in ("largest", "anti"):
        passes, _ = printed(capsys, monkeypatch, "CH4", noise=noise)
        assert len(passes) == len(set(passes)) and all("(" in p for p in passes[:-1])


@pytest.mark.parametrize("species, anti", [("H2O", True), ("H2O", False), ("CH4", True)])
def test_each_night_is_listed_once(capsys, monkeypatch, species, anti):
    _, lines = printed(capsys, monkeypatch, species, noise="anti", anti_snr=anti)
    assert [sum(night in line for line in lines) for night in NIGHTS] == [1, 1, 1]
