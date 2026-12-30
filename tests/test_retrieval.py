"""Free retrieval (sothis retrieve). The tests that need BeAR are skipped where it isn't installed."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")  # read when BeAR is loaded; these models are too small for threads
pytest.importorskip("h5py")
from fake_opacities import write_input_data  # noqa: E402

from sothis.retrieval import data as spectra  # noqa: E402
from sothis.retrieval import forward, opacities, retrieve  # noqa: E402
from sothis.retrieval.likelihood import Likelihood  # noqa: E402

needs_bear = pytest.mark.skipif(importlib.util.find_spec("sothis_bear") is None, reason="BeAR is not installed")
REGION = [(2305.0, 2325.0)]


@pytest.fixture(scope="module")
def input_data(tmp_path_factory):
    return write_input_data(tmp_path_factory.mktemp("prt"), wl_um=(2.30, 2.33), step=2)


@pytest.fixture(scope="module")
def tables(input_data, tmp_path_factory):
    return opacities.build(tmp_path_factory.mktemp("tables"), input_data, ["H2O", "CO"], REGION, sampling=2)


def test_retrieval_does_not_need_petitradtrans():
    code = ("import sys; sys.modules['petitRADTRANS'] = None; sys.modules['pyperclip'] = None; "
            "import sothis.retrieval.retrieve, sothis.stages.retrieve, sothis.retrieval.plots")
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------ opacities
def test_tables_hold_the_petitradtrans_cross_sections(input_data, tables):
    import h5py

    wavenumber = np.loadtxt(tables / "wavenumber_full.dat", skiprows=1)
    assert int(open(tables / "wavenumber_full.dat").readline()) == len(wavenumber)
    lines = (tables / "CO" / "filelist.dat").read_text().split("\n")
    pressure, temperature, name = lines[1 + 6 * 4 + 2].split()  # fifth pressure, third temperature
    with h5py.File(opacities.find_line_file(input_data, "CO")) as f:
        i = np.searchsorted(f["bin_edges"][:], wavenumber - 1e-9)
        assert float(pressure) == pytest.approx(f["p"][4]) and float(temperature) == pytest.approx(f["t"][2])
        expected = np.maximum(f["xsecarr"][4, 2][i], 1e-36)
    assert 10.0 ** np.fromfile(tables / "CO" / name, np.float32).astype(float) == pytest.approx(expected, rel=1e-4)


def test_tables_are_reused_and_missing_lines_named(input_data, tables):
    assert opacities.build(tables.parent, input_data, ["H2O", "CO"], REGION, sampling=2) == tables
    with pytest.raises(FileNotFoundError, match="No line-by-line opacities for NH3.*1H2-16O__FAKE"):
        opacities.find_line_file(input_data, "NH3")
    with pytest.raises(ValueError, match="does not cover"):
        opacities.build(tables.parent, input_data, ["CO"], [(2305.0, 2400.0)])


def test_bear_symbols_are_all_different():
    got = opacities.bear_symbols(["H2O", "CO", "13CO", "PH3", "O3", "H2O__HITEMP"])
    assert got["13CO"] == "13C16O" and got["H2O"] == "H2O"
    assert len(set(got.values())) == 6


# -------------------------------------------------------------- forward
def test_broadening_is_that_of_the_ccf_templates(monkeypatch):
    pytest.importorskip("PyAstronomy")
    monkeypatch.syspath_prepend(str(Path(forward.__file__).parents[1] / "analysis" / "utils"))
    from rotational_broadening import rotational_broadening

    wave = 2300 * np.exp(np.arange(6000) * 2e-6)
    flux = 1 - 0.5 * np.exp(-0.5 * ((wave - wave[3000]) / 0.01) ** 2)
    grid = forward.Grid(wave)
    ours = grid.convolve(flux, forward.broadening_kernel(grid.step_kms, 20.0, 0.81, 1e7))
    assert ours == pytest.approx(rotational_broadening(wave, flux, 0.81, 20.0), abs=2e-3)
    kernel = forward.broadening_kernel(0.6, 0.0, 0.81, 1e5)
    v = (np.arange(len(kernel)) - len(kernel) // 2) * 0.6
    assert 2.3548 * np.sqrt((kernel * v ** 2).sum()) == pytest.approx(3.0, abs=0.05)


def test_grid_keeps_the_gaps_apart():
    wave = np.concatenate([2300 * np.exp(np.arange(500) * 4e-6), 2400 * np.exp(np.arange(500) * 4e-6)])
    grid = forward.Grid(wave)
    assert list(grid.first) == [0, 500] and list(grid.last) == [500, 1000]
    flux = np.r_[np.ones(500), 5 * np.ones(500)]
    assert grid.convolve(flux, np.ones(51) / 51) == pytest.approx(flux)
    assert np.isnan(grid.positions(np.array([2350.0])))[0]
    assert grid.positions(wave[[3, 700]]) == pytest.approx([3, 700], abs=1e-6)


def test_node_profile_has_no_inversion():
    nodes = np.logspace(2, -6, 7)
    t = forward.node_profile(nodes, 4000.0, [0.8, 0.7, 0.9, 1.0, 0.9, 0.95], nodes)
    assert t[0] == pytest.approx(4000) and t[1] == pytest.approx(3200) and (np.diff(t) <= 1e-9).all()


def test_gradient_profile_is_smooth():
    nodes, pressure = np.logspace(2, -6, 7), np.logspace(2, -6, 801)
    constant = forward.gradient_profile(pressure, 2000.0, [0.1] * 7, nodes)
    assert constant == pytest.approx(2000 * pressure ** 0.1)
    t = forward.gradient_profile(pressure, 2000.0, [0.3, 0.1, 0.2, 0.0, 0.1, 0.0, 0.05], nodes)
    slope = np.gradient(np.log(t), np.log(pressure))
    assert (np.diff(t) <= 1e-9).all() and np.abs(np.diff(slope)).max() < 0.003
    assert slope[[0, 400]] == pytest.approx([0.3, 0.0], abs=2e-3)


def test_cloud_mixture_is_a_power_law():
    x = np.log(np.linspace(1400, 5300, 50) / opacities.CLOUD_WAVELENGTH)
    for slope in (0.0, -0.25, -1.0, -2.6, -3.75, -4.0):
        got = sum(share * np.exp(s * x) for s, share in forward.cloud_mixture(slope).items())
        assert got == pytest.approx(np.exp(slope * x), rel=0.02)
    with pytest.raises(ValueError, match="cloud_slope"):
        forward.cloud_mixture(0.5)


@needs_bear
def test_cloud_opacity_follows_the_slope(tables):
    """A thin cloud over a hot bottom: what it takes away is proportional to its opacity."""
    wl = forward.Planet(tables, ["CO"], levels=40).wavelength
    planet = forward.Planet(tables, ["CO"], levels=40, clouds="power")
    grey = forward.Planet(tables, ["CO"], levels=40, clouds=True)
    t = forward.eddington_profile(planet.pressure, 1700, 0.02, 4.2)

    def change(model, *slope):
        return 1 - model.spectrum(t, {"CO": 0.0}, 4.2, (1e-2, 0.01, 0.5, *slope)) / model.spectrum(t, {"CO": 0.0}, 4.2)

    assert change(planet, 0.0) == pytest.approx(change(grey), rel=1e-3)
    assert change(grey).min() > 1e-3
    expected = (wl / opacities.CLOUD_WAVELENGTH) ** -2.3
    assert change(planet, -2.3) / change(grey) == pytest.approx(expected, rel=0.03)


def test_older_tables_get_the_new_clouds(input_data, tables):
    import shutil

    shutil.rmtree(tables / "cloud-2")
    assert opacities.build(tables.parent, input_data, ["H2O", "CO"], REGION, sampling=2) == tables
    assert (tables / "cloud-2" / "filelist.dat").exists()


@needs_bear
def test_spectrum_of_an_isothermal_planet_is_a_blackbody(tables):
    planet = forward.Planet(tables, ["H2O", "CO"], levels=40)
    flux = planet.spectrum(np.full(40, 1500.0), {"H2O": 1e-4, "CO": 1e-4}, 4.0)
    wl = planet.wavelength * 1e-7  # cm
    h, c, k = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    blackbody = np.pi * 2 * h * c ** 2 / wl ** 5 / np.expm1(h * c / (wl * k * 1500))
    assert flux == pytest.approx(blackbody, rel=0.02)


@needs_bear
def test_lines_and_cloud(tables):
    planet = forward.Planet(tables, ["H2O", "CO"], levels=40, clouds=True)
    t = forward.eddington_profile(planet.pressure, 1700, 0.02, 4.2)

    def depth(flux):
        return 1 - np.percentile(flux, 1) / np.percentile(flux, 99)

    clear = planet.spectrum(t, {"H2O": 1e-3, "CO": 1e-3}, 4.2)
    cloudy = planet.spectrum(t, {"H2O": 1e-3, "CO": 1e-3}, 4.2, cloud=(1e-2, 10.0, 0.5))
    empty = planet.spectrum(t, {"H2O": 0.0, "CO": 0.0}, 4.2)
    assert depth(clear) > 0.3 and depth(empty) < 0.02
    assert depth(cloudy) < 0.5 * depth(clear) and cloudy.mean() < clear.mean()


# ----------------------------------------------------- data and likelihood
def fake_nights(wave, contrast, scales, noise, seed=0):
    """A merged table with one piece per night: ``scale * contrast`` + noise, with errors 2x too small."""
    rng = np.random.default_rng(seed)
    pixels = np.linspace(wave[0] * 1.001, wave[-1] * 0.999, 3000)
    table = {}
    for (night, scale), s in zip(scales.items(), noise):
        table[f"{night}_1.wavelength"] = pixels
        table[f"{night}_1.flux"] = (scale * np.interp(pixels, wave, contrast) + rng.normal(0, s, len(pixels))
                                    + np.median(contrast) * np.sin(pixels / 5))  # slow: the filter removes it
        table[f"{night}_1.error"] = np.full(len(pixels), s / 2)
    return pd.DataFrame(table)


def test_flux_and_error_scales_are_recovered(tmp_path):
    wave = 2300 * np.exp(np.arange(6000) * 2e-6)
    contrast = 1e-4 * (1 + 0.5 * np.sin(np.log(wave) * 60000))
    true = {"2025-01-01_K2166": 1.0, "2025-01-02_K2166": 3.0, "2025-01-03_H1567": 1.0}
    fake_nights(wave, contrast, true, [2e-5, 2e-5, 2e-5]).to_parquet(tmp_path / "m.parquet")
    data = spectra.read_merged(tmp_path / "m.parquet", skip=["H"])
    assert {p.night for p in data} == {"2025-01-01_K2166", "2025-01-02_K2166"}
    lo, hi = spectra.regions(data)[0]
    assert lo < data[0].wavelength[0] and hi > data[0].wavelength[-1] and len(spectra.regions(data)) == 1
    like = Likelihood(data, forward.Grid(wave))
    fit = like.fit(contrast, 0.0)
    assert fit["scale"] == pytest.approx([1.0, 3.0], abs=0.05)
    assert fit["error_scale"] == pytest.approx([2, 2], rel=0.05)
    assert fit["lnl"] > like(contrast, 3.0) and like(-contrast, 0.0) == 0.0  # a negative planet is no planet
    fake_nights(wave, contrast, dict.fromkeys(true, 2.0), [2e-5] * 3).to_parquet(tmp_path / "m.parquet")
    like = Likelihood(spectra.read_merged(tmp_path / "m.parquet"), forward.Grid(wave), "all")
    assert like.fit(contrast, 0.0)["scale"] == pytest.approx([2.0], abs=0.05)


def test_radius_ties_the_flux_scales(tmp_path):
    wave = 2300 * np.exp(np.arange(6000) * 2e-6)
    contrast = 1e-4 * (1 + 0.5 * np.sin(np.log(wave) * 60000))
    fake_nights(wave, contrast, {"2025-01-01_K2166": 2.25, "2025-01-02_K2166": 2.25}, [2e-5, 2e-5]).to_parquet(tmp_path / "m.parquet")
    like = Likelihood(spectra.read_merged(tmp_path / "m.parquet"), forward.Grid(wave), flux_error=0.1)
    free = like.fit(contrast, 0.0)["lnl"]
    radii = np.arange(1.0, 2.01, 0.05)
    lnl = [like(contrast, 0.0, r) for r in radii]
    assert radii[np.argmax(lnl)] == pytest.approx(1.5) and max(lnl) == pytest.approx(free, abs=0.5)
    # lines twice too deep: fine with a free scale, not with the radius given
    assert like(2 * contrast, 0.0) == pytest.approx(free) and like(2 * contrast, 0.0, 1.5) < free - 20
    one = Likelihood(like.data, like.grid, flux_error=0.1, free_flux=["2025-01-02_K2166"])(2 * contrast, 0.0, 1.5)
    assert free - one == pytest.approx(0.5 * 5 ** 2, abs=1)  # the other night is 50% too faint: 5 sigma
    assert Likelihood(like.data, like.grid, free_flux=["K"])(2 * contrast, 0.0, 1.5) == pytest.approx(free)
    weak = Likelihood(like.data, like.grid, flux_error=0.1, noise_factor=4)
    assert weak(contrast, 0.0) == pytest.approx(free / 16)
    # the calibration keeps its full weight: with little weight on the lines the scales go to the radius
    pulled, before = (x.fit(2 * contrast, 0.0, 1.5) for x in (weak, like))
    assert (pulled["scale"] > before["scale"]).all() and pulled["lnl"] > before["lnl"] / 16 - 25
    # one factor per night: each night's gain is divided by its own; the same for all is one number
    both = Likelihood(like.data, like.grid, noise_factor={"all": 4, "2025-01-02_K2166": 2}).fit(contrast, 0.0)
    gain = like.fit(contrast, 0.0)["piece_lnl"]
    second = np.array([p.night == "2025-01-02_K2166" for p in like.data])
    assert both["lnl"] == pytest.approx(gain[second].sum() / 4 + gain[~second].sum() / 16)
    assert Likelihood(like.data, like.grid, flux_error=0.1, noise_factor={"all": 1, "K": 4})(contrast, 0.0, 1.4) == pytest.approx(
        weak(contrast, 0.0, 1.4))
    loose = Likelihood(like.data, like.grid, flux_error=1e3)
    assert loose(2 * contrast, 0.0, 1.5) == pytest.approx(free, abs=0.01)


def test_masked_pixels_are_left_out(tmp_path):
    wave = 2300 * np.exp(np.arange(6000) * 2e-6)
    table = fake_nights(wave, 1e-4 * np.ones(6000), {"2025-01-01_M4368": 1.0}, [2e-5])
    table.loc[100:899, "2025-01-01_M4368_1.error"] = 1e6  # the first 100 are then too short a piece
    table.to_parquet(tmp_path / "m.parquet")
    pieces = spectra.read_merged(tmp_path / "m.parquet")
    assert sum(len(p.flux) for p in pieces) == 2100 and max(p.error.max() for p in pieces) < 1
    low, high = pieces[0].wavelength[[1000, 1499]]
    rest = spectra.read_merged(tmp_path / "m.parquet", skip_wavelengths=[[low, high]])
    assert sum(len(p.flux) for p in rest) == 1600
    assert not any(((p.wavelength >= low) & (p.wavelength <= high)).any() for p in rest)


def test_photometry_is_the_contrast_of_the_covered_part():
    wave = np.r_[2000 * np.exp(np.arange(5000) * 1e-5), 2200 * np.exp(np.arange(5000) * 1e-5)]
    contrast = np.where(wave < 2150, 1e-4, 3e-4)
    bands = [{"wavelengths": [2000, 2100], "contrast": 4e-4, "error": 1e-5}, {"wavelengths": [2205, 2300], "contrast": 1.2e-3, "error": 1e-4}]
    seen = retrieve.Photometry(bands, wave, np.ones(len(wave)), 1e-5)
    assert seen.model(contrast, 2.0) == pytest.approx([4e-4, 1.2e-3]) and seen.lnl(contrast, 2.0) == pytest.approx(0)
    assert seen.covered == pytest.approx([1, 1], abs=0.01)
    assert retrieve.Photometry(bands[:1], wave, np.ones(len(wave)), 1e-5).lnl(1.1 * contrast, 2.0) == pytest.approx(-8)
    with pytest.raises(ValueError, match="cover only 0%"):
        retrieve.Photometry([{**bands[0], "wavelengths": [2400, 2500]}], wave, np.ones(len(wave)), 1e-5)


def test_velocity_is_positive_for_a_receding_planet(tmp_path):
    wave = 2300 * np.exp(np.arange(6000) * 2e-6)
    contrast = 1e-4 * np.exp(-0.5 * ((wave - wave[3000]) / 0.03) ** 2)
    moved = np.interp(wave / (1 + 10 / forward.C_KMS), wave, contrast)
    fake_nights(wave, moved, {"2025-01-01_K2166": 1.0}, [1e-6]).to_parquet(tmp_path / "m.parquet")
    like = Likelihood(spectra.read_merged(tmp_path / "m.parquet"), forward.Grid(wave))
    v = np.arange(-20, 21, 1.0)
    assert v[np.argmax([like(contrast, x) for x in v])] == 10


# ------------------------------------------------------------- whole run
SETTINGS = {"planet": "bet Pic b", "species": ["H2O", "CO"], "profile": "eddington", "clouds": False,
            "flux_scale": "night", "skip": [], "epsilon": 0.81, "resolution": 1e5, "sampling": 2, "levels": 30,
            "gpu": False, "cores": 1, "live_points": 100, "effective_samples": 500, "seed": 1, "star_file": None}


def test_priors():
    free, fixed = retrieve.parameter_ranges({**SETTINGS, "priors": {"log_g": 4.18, "log_CO": [-6, -2]}})
    assert fixed == {"log_g": 4.18} and free["log_CO"] == (-6, -2) and "log_g" not in free
    assert "radius" not in free and retrieve.parameter_ranges({**SETTINGS, "priors": {"radius": [1.2, 1.8]}})[0]["radius"] == (1.2, 1.8)
    given = {**SETTINGS, "priors": {"log_g": {"mean": 4.2, "error": 0.1}}}
    assert retrieve.parameter_ranges(given)[0]["log_g"] == pytest.approx((3.7, 4.7))
    drawn = np.array([retrieve._unit_to_range(np.array([u, u]), np.array([[3.7, 4.7], [0, 2]]), np.array([[4.2, 0.1], [np.nan] * 2]))
                      for u in (0.15866, 0.5, 0.84134)])
    assert drawn[:, 0] == pytest.approx([4.1, 4.2, 4.3], abs=1e-3) and drawn[1, 1] == 1
    with pytest.raises(ValueError, match="log_g.*mean"):
        retrieve.parameter_ranges({**SETTINGS, "priors": {"log_g": {"mean": 4.2}}})
    with pytest.raises(ValueError, match="photometry needs a radius"):
        retrieve.parameter_ranges({**SETTINGS, "photometry": [1], "priors": {}})
    with pytest.raises(ValueError, match="radius"):
        retrieve.parameter_ranges({**SETTINGS, "priors": {"radius": 0}})
    with pytest.raises(ValueError, match="unknown.*log_NH3"):
        retrieve.parameter_ranges({**SETTINGS, "priors": {"log_NH3": [-6, -2]}})
    with pytest.raises(ValueError, match="lowest, highest"):
        retrieve.parameter_ranges({**SETTINGS, "priors": {"log_CO": [-2, -6]}})
    free, _ = retrieve.parameter_ranges({**SETTINGS, "profile": "gradients", "clouds": "power"})
    assert {"T_1bar", "T_gradient_7", "f_sed", "cloud_slope"} <= set(free) and "T_int" not in free
    with pytest.raises(ValueError, match="cloud_slope"):
        retrieve.parameter_ranges({**SETTINGS, "clouds": "power", "priors": {"cloud_slope": [-5, 0]}})


CLOUDY = {"log_P_cloud": -1.0, "log_k_cloud": -1.0, "f_sed": 2.0}


@needs_bear
@pytest.mark.parametrize("cloudy", [False, True, "power"])
def test_retrieval_finds_an_injected_planet(input_data, tables, tmp_path, cloudy):
    pytest.importorskip("nautilus")
    pytest.importorskip("corner")
    pytest.importorskip("pybaselines")
    star = tmp_path / "star.dat"
    np.savetxt(star, np.c_[np.linspace(22000, 24000, 50), np.full(50, 2.0)])  # Angstrom, log10 flux
    settings = {**SETTINGS, "star_file": str(star), "folder": str(tmp_path / "out"), "tables": str(tables.parent),
                "opacities": str(input_data), "spectrum": str(tmp_path / "m.csv"),
                "priors": {"log_g": 4.2, "vsini": 20.0, "log_k_IR": -1.7, "T_int": 1700.0,
                           "log_H2O": [-6, -2], "log_CO": [-6, -2], "velocity": [-15, 15]}}
    if cloudy:  # with a radius: only the first night's brightness is known
        settings |= {"clouds": True, "flux_error": 0.05, "free_flux": ["2025-01-02_K2166"]}
        settings["priors"] |= CLOUDY | {"radius": [0.5, 2.0], "log_g": {"mean": 4.2, "error": 0.05}}
    smooth = {"T_1bar": 2100.0} | {f"T_gradient_{i}": g for i, g in enumerate((0.2, 0.2, 0.15, 0.1, 0.05, 0.0, 0.0), 1)}
    if cloudy == "power":  # and the smooth temperature profile, with its middle free
        settings |= {"clouds": "power", "profile": "gradients"}
        settings["priors"] = {k: v for k, v in settings["priors"].items() if k not in ("log_k_IR", "T_int")} | smooth | {
            "cloud_slope": -2.0, "T_1bar": [1500, 3000], "T_gradient_3": [0, 0.4]}
    model = retrieve.Model(settings, tables)
    truth = {"log_H2O": -3.5, "log_CO": -3.0, "log_g": 4.2, "vsini": 20.0, "log_k_IR": -1.7, "T_int": 1700.0} | CLOUDY | smooth | {"cloud_slope": -2.0}
    contrast = model.contrast(truth)
    if cloudy:
        settings["photometry"] = [{"wavelengths": REGION[0], "contrast": float(contrast.mean()), "error": float(contrast.mean() / 20)}]
    wave = model.planet.wavelength * (1 + 4 / forward.C_KMS)
    nights = {"2025-01-01_K2166": 1.0, "2025-01-02_K2166": 2.0}
    fake_nights(wave, contrast, nights, [0.1 * np.ptp(contrast)] * 2).to_csv(tmp_path / "m.csv", index=False)

    summary = retrieve.retrieve(settings)
    for name, value in ({"log_H2O": -3.5, "log_CO": -3.0, "velocity": 4.0} | ({"radius": 1.0} if cloudy else {})).items():
        got = summary["parameters"][name]
        assert abs(got["median"] - value) < 4 * max(got["plus"], got["minus"]), name
        assert got["plus"] < 1.0
    out = tmp_path / "out"
    assert json.loads((out / "summary.json").read_text())["nights"] == 2
    scales = pd.read_csv(out / "nights.csv")["flux_scale"].to_numpy()
    assert scales[1] / scales[0] == pytest.approx(2, rel=0.1)
    for name in ("corner.png", "temperature.png", "fit.png", "posterior.csv"):
        assert (out / name).stat().st_size > 1000
    names = sorted(p.name for p in (out / "templates").glob("*.csv"))
    assert len(names) == 3 and all("_planet-betPicb.csv" in n and "_vmr-" in n for n in names)
    table = pd.read_csv(out / "templates" / names[0])
    assert {"wavelength", "flux", "flux.no_baseline", "stellar_flux", "contrast", "weight.mask"} <= set(table)


# ------------------------------------------------------ config and command
def config(tmp_path, **retrieval):
    from sothis.config import Config

    return Config.from_dict({"target": "bet Pic", "project": str(tmp_path), "retrieve": retrieval,
                             "observations": [{"name": "2025-01-01_K2166"}]}, tmp_path)


def test_config_section(tmp_path):
    from sothis.config import ConfigError

    r = config(tmp_path, species="H2O", skip="H", resolution="1e5", opacities="data").retrieve
    assert (r.species, r.skip, r.resolution, r.opacities) == (["H2O"], ["H"], 1e5, tmp_path / "data")
    assert config(tmp_path).retrieve.species == ["H2O", "CO"]
    assert [config(tmp_path, clouds=c).retrieve.clouds for c in (False, True, "grey", "power")] == [False, True, True, "power"]
    for wrong in ({"colour": 1}, {"profile": "x"}, {"clouds": "x"}, {"clouds": 2}, {"flux_scale": "band"}, {"flux_error": 0}, {"skip_wavelengths": [3470, 3530]}, {"skip_wavelengths": [[3530, 3470]]}, {"noise_factor": 0.5}, {"noise_factor": {"H": 9}}, {"noise_factor": {"all": 4, "H": 0}}, {"photometry": [{"contrast": 1e-4}]}, {"free_flux": ["H"], "flux_scale": "all"}, {"species": ["CO", "CO"]}, {"name": "a/b"},
                  {"sampling": 0}, {"levels": "many"}):
        with pytest.raises(ConfigError, match="retrieve"):
            config(tmp_path, **wrong)


def test_one_planet_by_letter_name_or_number(tmp_path, monkeypatch):
    from sothis import cli
    from sothis.config import Config, ConfigError
    from sothis.stages import retrieve as stage

    def raw(planet=None, analysed=None):
        return {"target": {"name": "bet Pic", "planets": ["b", "c"]}, "project": str(tmp_path),
                "analyse": {"planet": analysed}, "retrieve": {"planet": planet}}

    for planet, analysed, wanted in ((None, None, 0), ("c", None, 1), ("bet Pic c", None, 1), (1, None, 1), ("0", "c", 0),
                                     (None, "c", 1), ("b", "c", 0)):
        assert Config.from_dict(raw(planet, analysed), tmp_path).retrieved_planet() == wanted
    for wrong in ("e", ["b", "c"], -1):
        with pytest.raises(ConfigError, match="planet"):
            Config.from_dict(raw(wrong), tmp_path)

    (tmp_path / "spectra").mkdir()
    for i in (0, 1):
        (tmp_path / f"spectra/postavg_planet_spectrum_bgsub_nomodel_{i}_preprocessed_allspectra.parquet").write_bytes(b"x")
    monkeypatch.setattr(stage, "missing", list)
    monkeypatch.setattr(stage, "run", lambda *a, **k: None)
    file = tmp_path / "c.yaml"
    file.write_text(json.dumps(raw("b")))
    assert cli.main(["retrieve", str(file), "--planet", "c"]) == 0
    settings = json.loads((tmp_path / "retrieval/retrieval/settings.json").read_text())
    assert settings["planet"] == "bet Pic c" and "nomodel_1" in settings["spectrum"]


def test_stage_says_what_is_not_installed(tmp_path, monkeypatch):
    from sothis.runner import StepFailed
    from sothis.stages import retrieve as stage

    monkeypatch.setitem(stage.NEEDED, "no_such_module", "BeAR")
    with pytest.raises(StepFailed, match="optional part and lacks.*BeAR.*packaging/bear"):
        stage.run_stage(config(tmp_path))


def test_stage_keeps_finished_runs_and_refuses_mixed_ones(tmp_path, monkeypatch):
    from sothis.runner import StepFailed
    from sothis.stages import retrieve as stage

    monkeypatch.setattr(stage, "missing", list)
    with pytest.raises(StepFailed, match="steps collect preprocess merge"):
        stage.run_stage(config(tmp_path))
    spectra_dir = tmp_path / "spectra"
    spectra_dir.mkdir(exist_ok=True)
    (spectra_dir / "postavg_planet_spectrum_bgsub_nomodel_0_preprocessed_allspectra.parquet").write_bytes(b"x")
    calls = []

    def fake_run(cmd, cwd, **kw):
        calls.append(kw["env"]["OMP_NUM_THREADS"])
        (cwd / "checkpoint.hdf5").write_text("x")
        (cwd / "summary.json").write_text("{}")

    monkeypatch.setattr(stage, "run", fake_run)
    stage.run_stage(config(tmp_path, cores=3))
    settings = json.loads((tmp_path / "retrieval" / "retrieval" / "settings.json").read_text())
    assert settings["planet"] == "bet Pic b" and settings["cores"] == 3 and calls == ["1"]
    stage.run_stage(config(tmp_path, cores=5))  # finished, and the number of cores changes nothing
    assert len(calls) == 1
    with pytest.raises(StepFailed, match="other settings \\(levels\\)"):
        stage.run_stage(config(tmp_path, levels=80))
    stage.run_stage(config(tmp_path, levels=80, name="more-levels"))
    stage.run_stage(config(tmp_path, levels=80), force=True)
    assert len(calls) == 3
