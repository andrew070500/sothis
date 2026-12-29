"""Planet CCF with ``night_weights: sensitivity`` and ``likelihood``."""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tqdm")
from test_night_weights import NIGHTS, tables  # noqa: E402
from test_subtract import _cfg, fixed_velocity, night_table, template  # noqa: E402,F401
import weighted_ccf_refactored as W  # noqa: E402
from sothis.stages import analyse  # noqa: E402

NEW = ("sensitivity", "likelihood")
V = np.linspace(-300, 300, 61)  # coarse, to be quick
ZERO = 30  # index of 0 km/s
WINGS = np.abs(V) > W.peak_kms + 30


def ccf(planet, other, model, species=("H2O",), **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return W.run_weighted_ccf(planet, model, planet="x", species=list(species), vmr="1", model_path="m", rv_min=0,
                                  exotic_mol=not {"H2O", "CO"} & set(species), velocities=V, anti_spectra=other, **kw)


def uneven(model, strength, seed, noises=(0.3, 0.3, 3.0)):
    """Three nights with the same planet, the last one with much more noise."""
    return pd.concat([night_table([(strength, model)], seed + i, n, noise=s)
                      for i, (n, s) in enumerate(zip(NIGHTS, noises))], axis=1)


def shares(capsys, *args, **kw):
    """The printed share of every night."""
    capsys.readouterr()
    W.run_weighted_ccf(*args, **kw)
    text = capsys.readouterr().out.split("share of each observation")[1]
    return {n: float(text.split(n + ": ")[1].split("%")[0]) / 100 for n in NIGHTS}


@pytest.mark.parametrize("weights", NEW)
def test_noisy_night_counts_less(weights, capsys):
    model = template(1)
    planet, other = uneven(model, 0.15, 10), uneven(model, 0, 20)
    snr = {w: ccf(planet, other, model, night_weights=w, noise="anti")["ccf_snr"] for w in ("equal", weights)}
    assert snr[weights] > 1.05 * snr["equal"]
    share = shares(capsys, planet, model, planet="x", species=["H2O"], vmr="1", model_path="m", exotic_mol=False, rv_min=0,
                   velocities=V, anti_spectra=other, night_weights=weights, noise="auto")
    assert sum(share.values()) == pytest.approx(1, abs=0.002)
    assert share[NIGHTS[2]] < 0.5 * share[NIGHTS[0]]


def test_likelihood_gives_the_strength_of_the_signal():
    """Without noise in the way, the curve is strength x sqrt(norm), and the model with itself is sqrt(norm)."""
    model = template(2)
    out = ccf(tables(model, (0.5,) * 3, 30), tables(model, (0,) * 3, 40), model, night_weights="likelihood", noise="largest")
    df = out["ccf_df"]
    assert abs(V[df["ccf"].to_numpy().argmax()]) <= 4
    assert df["ccf"][ZERO] == pytest.approx(df["auto_ccf"][ZERO], rel=0.1)  # auto_ccf is scaled to the peak
    assert out["ccf_snr"] == pytest.approx(df["ccf"][np.abs(V) <= W.peak_kms].max() / df["noise"].iloc[0])


def test_sensitivity_weights_do_not_see_the_planet_side(capsys):
    model = template(3)
    other = uneven(model, 0, 60)
    kw = dict(planet="x", species=["H2O"], vmr="1", model_path="m", exotic_mol=False, rv_min=0, velocities=V,
              anti_spectra=other, night_weights="sensitivity", noise="auto")
    assert shares(capsys, uneven(model, 0, 50), model, **kw) == shares(capsys, uneven(model, 2, 70), model, **kw)


@pytest.mark.parametrize("weights", NEW)
@pytest.mark.parametrize("noise", ["auto", "largest", "anti"])
@pytest.mark.parametrize("species, anti", [("H2O", True), ("H2O", False), ("CH4", True)])
def test_every_combination(weights, noise, species, anti):
    model = template(4)
    planet, other = tables(model, (0.3,) * 3, 70), tables(model, (0,) * 3, 80)
    reference = pd.DataFrame({"value": 1.0}, index=[f"{n}.{k}" for n in NIGHTS for k in ("snr", "correction_factor")])
    out = ccf(planet, other, model, species=(species,), reference_weights=reference, night_weights=weights, noise=noise, anti_snr=anti)
    assert np.isfinite(out["ccf_df"].to_numpy()).all() and out["ccf_snr"] > 5
    assert abs(V[out["ccf"].argmax()]) <= 4
    if weights == "sensitivity" and noise == "largest":  # both code paths give the same curve
        same = ccf(planet, other, model, species=(species,), reference_weights=reference, night_weights=weights,
                   noise="anti", anti_snr=anti)["ccf"]
        assert np.allclose(out["ccf"], same, atol=1e-6 * same.max())


@pytest.mark.parametrize("weights", NEW)
def test_one_night_and_a_night_without_data(weights):
    model = template(5)
    one = ccf(night_table([(0.5, model)], 1), night_table([], 2), model, night_weights=weights, noise="auto")
    assert one["ccf_snr"] > 5
    planet, other = tables(model, (0.3,) * 3, 10), tables(model, (0,) * 3, 20)
    gone = [c for c in planet if c.startswith(NIGHTS[1]) and ".flux" in c]
    planet[gone] = other[gone] = np.nan
    out = ccf(planet, other, model, night_weights=weights, noise="auto")
    assert np.isfinite(out["ccf"]).all() and out["ccf_snr"] > 5


@pytest.mark.parametrize("weights", NEW)
def test_chunk_left_out_of_the_ccf_is_left_out_here_too(weights):
    """Chunk 6 of H1567 always has weight 0: a signal there must not come back with other weights."""
    model = template(6)
    planet, other = tables(model, (0.3,) * 3, 10), tables(model, (0,) * 3, 20)
    plain = ccf(planet, other, model, night_weights=weights, noise="auto")["ccf"]
    for t in (planet, other):
        for k in ("wavelength", "flux", "flux.no_baseline", "error"):
            t[f"{NIGHTS[0]}_6.{k}"] = t[f"{NIGHTS[0]}_1.{k}"]
    assert np.allclose(ccf(planet, other, model, night_weights=weights, noise="auto")["ccf"], plain)


def test_results_of_other_weights_get_their_own_files(tmp_path):
    name = "postavg_planet_spectrum_bgsub_nomodel_0.dat"
    names = {}
    for weights in (None, "equal", "sensitivity", "likelihood", "snr"):
        cfg = _cfg(tmp_path, {"models": ["H2O"]}, models=("H2O", "CH4"))
        if weights:
            cfg.analyse.ccf_options["night_weights"] = weights
        names[weights] = [d.name.removeprefix(Path(name).stem) for *_, d in analyse.Analysis(cfg)._planet_ccfs(name, "bet Pic b", False)]
    assert names[None] == names["equal"] and names["equal"][0] == "_H2O_1.00e-04.ccf"
    assert names["likelihood"] == ["_likelihood-weights" + n for n in names["equal"]]
    assert len({n for v in names.values() for n in v}) == 4 * len(names["equal"])


def test_plot_title_names_the_weights(tmp_path, monkeypatch):
    from sothis.analysis import plot

    cfg = _cfg(tmp_path, None)
    an = analyse.Analysis(cfg)
    an.results.mkdir(parents=True, exist_ok=True)
    for f in ("x_H2O_1.00e-04", "x_likelihood-weights_H2O_1.00e-04", "x_snr-weights_minus-H2O_CH4_1.00e-04"):
        (an.results / f"{f}.ccf").write_text("")
    titles = []
    monkeypatch.setattr(an, "_current_ccfs", lambda: None)
    monkeypatch.setattr(plot, "plot_ccf", lambda ccf, png, title, show: titles.append(title))
    an.plot(False)
    assert titles == ["H2O", "H2O, likelihood weights", "CH4 (H2O subtracted), snr weights"]


@pytest.mark.parametrize("weights", NEW)
def test_config_accepts_them(weights, tmp_path):
    from sothis.config import Config

    (tmp_path / "c.yaml").write_text(f"target: {{name: bet Pic}}\nproject: {tmp_path}\nanalyse: {{ccf_options: {{night_weights: {weights}}}}}\n")
    with contextlib.redirect_stdout(io.StringIO()):
        assert Config.load(tmp_path / "c.yaml").analyse.ccf_options["night_weights"] == weights
