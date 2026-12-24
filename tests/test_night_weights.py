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


def ccf(planet, other, model, species=("H2O",), **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return W.run_weighted_ccf(planet.copy(), model.copy(), planet="x", species=list(species), vmr="1", model_path="m",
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
