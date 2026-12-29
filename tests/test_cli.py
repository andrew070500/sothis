from pathlib import Path

import pytest
import yaml

from sothis import cli
from sothis.config import Config, ConfigError
from sothis.headers import night_of
from sothis.layout import ProjectLayout
from sothis.stages import extract, analyse

PKG = Path(cli.__file__).parent
EXTRACTION = PKG / "extraction"


def write_cfg(tmp_path, **over):
    data = {
        "target": {"name": "bet Pic", "planets": ["b"]},
        "project": str(tmp_path / "proj"),
        "observations": [{"name": "2022-04-05_M4368"}],
    }
    data.update(over)
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_example_config_loads():
    cfg = Config.load(cli.EXAMPLE)
    assert cfg.target == "bet Pic"
    assert cfg.project.is_absolute()
    assert cfg.extract.script == "PSF_subtraction_all_rows"


def test_unknown_key_is_reported(tmp_path):
    p = write_cfg(tmp_path, extract={"knotz": True})
    with pytest.raises(ConfigError, match="knotz"):
        Config.load(p)


def test_relative_paths_follow_config_file(tmp_path):
    p = write_cfg(tmp_path, project="proj", observations=[{"raw": "eso/night"}])
    cfg = Config.load(p)
    assert cfg.project == tmp_path / "proj"
    assert cfg.observations[0].raw == tmp_path / "eso" / "night"


@pytest.mark.parametrize("date_obs,night", [
    ("2022-04-11T00:30:23.258", "2022-04-11"),   # UT date, as RawDataset.name
    ("2022-04-05T23:50:00", "2022-04-05"),
])
def test_night_label(date_obs, night):
    assert night_of(date_obs) == night


def test_layout_ignores_project_dirs(tmp_path):
    lay = ProjectLayout(tmp_path)
    lay.create()
    (tmp_path / "2022-04-05_M4368").mkdir()
    assert [o.name for o in lay.observations()] == ["2022-04-05_M4368"]


def test_extract_builds_routine_arguments(tmp_path, monkeypatch):
    cfg = Config.load(write_cfg(tmp_path, extract={"normalised_total_flux": False, "extraction": "both"}))
    dirs = ProjectLayout(cfg.project).observation("2022-04-05_M4368")
    dirs.extr.mkdir(parents=True)
    (dirs.extr / "cr2res_obs_nodding_trace_wave_A.fits").touch()
    for i in range(3):
        (dirs.extr / f"cr2res_util_calib_science_AmB_indiv_{i}.fits").touch()
        (dirs.extr / f"cr2res_util_calib_science_BmA_indiv_{i}.fits").touch()
    calls = []
    monkeypatch.setattr(extract, "run", lambda cmd, **kw: calls.append(cmd))
    extract.run_stage(cfg)
    cmd = calls[0]
    assert cmd[cmd.index("-obs_num") + 1] == "6"          # 2 x AmB files, as PSF_routine.sh
    assert cmd[cmd.index("-ntf") + 1] == ""              # False under argparse type=bool
    assert cmd[cmd.index("-f") + 1].endswith("2022-04-05_M4368/extr/")
    assert cmd[cmd.index("-em") + 1:] == ["betapicb"]      # from target 'bet Pic' + planet b
    assert calls[1][calls[1].index("-em") + 1:] == ["all"]


@pytest.mark.parametrize("extract,mode,planets", [
    ({}, "all_rows", ["betapicb"]),
    ({"modes": ["all"]}, "all_rows", ["betapicb"]),
    ({"modes": ["betapicb", "betapicc"]}, "planets", ["betapicb", "betapicc"]),
    ({"extraction": "both", "planets": ["betapicc"]}, "both", ["betapicc"]),
])
def test_extraction_option(tmp_path, extract, mode, planets):
    cfg = Config.load(write_cfg(tmp_path, extract=extract))
    assert (cfg.extract.extraction, cfg.extract.planets) == (mode, planets)


def test_extract_missing_reduction_is_clear(tmp_path):
    cfg = Config.load(write_cfg(tmp_path))
    with pytest.raises(Exception, match="sothis reduce"):
        extract.run_stage(cfg)


def test_analyse_rejects_unknown_step(tmp_path):
    cfg = Config.load(write_cfg(tmp_path))
    with pytest.raises(Exception, match="Unknown analyse steps"):
        analyse.run_stage(cfg, steps=["ccff"])


def test_no_personal_paths():
    hits = []
    for p in PKG.rglob("*.py"):
        for n, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if "/srv/local" in line or "/Users/" in line:
                hits.append(f"{p.name}:{n}")
    assert hits == []


def test_parser_has_all_commands():
    p = cli.build_parser()
    for c in ("init", "check", "status", "reduce", "extract", "analyse", "run"):
        assert p.parse_args([c, "x.yaml"]).command == c


def test_whereistheplanet_runs_on_current_orbitize(monkeypatch):
    pytest.importorskip("orbitize")
    pytest.importorskip("h5py")
    import sys
    monkeypatch.syspath_prepend(str(EXTRACTION))
    from astropy.time import Time
    from whereistheplanet.whereistheplanet.whereistheplanet import predict_planet
    sep_mas = predict_planet("betapicb", Time("2022-04-05"))[2][0]
    assert 400 < sep_mas < 600


def test_unknown_reducer_is_reported(tmp_path):
    from sothis.stages import reduce
    cfg = Config.load(write_cfg(tmp_path, reduce={"reducer": "pycriress"}))
    with pytest.raises(Exception, match="crires_lm, pycrires, hirise"):
        reduce.run_stage(cfg)


def test_hirise_needs_its_section(tmp_path):
    from sothis.stages import reduce
    cfg = Config.load(write_cfg(tmp_path, reduce={"reducer": "hirise"}))
    with pytest.raises(Exception, match="Set 'hirise: config:'"):
        reduce.run_stage(cfg)


def test_pycrires_nights_skip_extract(tmp_path, monkeypatch):
    cfg = Config.load(write_cfg(tmp_path, reduce={"reducer": "pycrires"}))
    called = []
    monkeypatch.setattr(extract, "extract_observation", lambda *a, **k: called.append(a))
    extract.run_stage(cfg)
    assert called == []


def test_science_summary_from_headers(tmp_path):
    from astropy.io import fits
    from sothis.headers import scan_raw, summarise_science
    for i, (nod, t) in enumerate([("A", "00:30"), ("B", "00:31"), ("A", "00:32"), ("B", "00:33")]):
        h = fits.Header()
        h["INSTRUME"] = "CRIRES"
        h["OBJECT"] = "bet Pic b"
        h["DATE-OBS"] = f"2022-04-11T{t}:00"
        for k, v in {"DPR CATG": "SCIENCE", "DPR TYPE": "OBJECT", "INS WLEN ID": "M4368",
                     "DET SEQ1 DIT": 20.0, "DET NDIT": 1, "SEQ NODPOS": nod}.items():
            h[f"HIERARCH ESO {k}"] = v
        name = f"CRIRES_SPEC_{i}.fits" if i % 2 else f"CRIRE.2022-04-11T{t}:00.000.fits"  # both namings
        fits.PrimaryHDU(header=h).writeto(tmp_path / name)
    fits.PrimaryHDU().writeto(tmp_path / "not_crires.fits")
    s = summarise_science(scan_raw(tmp_path))
    assert (s.name, s.dit, s.n_a, s.n_b) == ("2022-04-11_M4368", 20.0, 2, 2)


def test_reduction_env(tmp_path, monkeypatch):
    import os, sys
    from sothis.stages import reduce
    cfg = Config.load(write_cfg(tmp_path, reduce={"molecfit_plugins": "/opt/mf"}))
    dirs = ProjectLayout(cfg.project).observation("n")
    dirs.extr.mkdir(parents=True)
    env = reduce._reduction_env(cfg, dirs)
    assert env["MOLECFIT_BACKEND"] == "auto" and env["MF_WLC_MAX"] == "0.03"
    assert env["MOLECFIT_RECIPE_DIR"] == "/opt/mf"
    py = Path(env["PATH"].split(os.pathsep)[0]) / "python"
    assert py.is_file() and not py.is_symlink() and sys.executable in py.read_text()


def test_reduce_refuses_paths_with_spaces(tmp_path, monkeypatch):
    from sothis.stages import reduce
    cfg = Config.load(write_cfg(tmp_path, project=str(tmp_path / "my proj")))
    monkeypatch.setattr(reduce, "run", lambda *a, **k: None)
    with pytest.raises(Exception, match="contains a space"):
        reduce.run_stage(cfg)


def test_star_dat_repacked_for_locate_telluric_lines(tmp_path):
    import numpy as np
    import pandas as pd
    from astropy.io import fits
    from sothis.stages.analyse import star_dat_to_cr2res_fits
    wl = np.linspace(2000, 2100, 100)
    flux = np.arange(100.0)
    flux[5] = np.nan
    np.savetxt(tmp_path / "star.dat", np.column_stack([wl, flux, flux * 0.1]))
    star_dat_to_cr2res_fits(tmp_path / "star.dat", tmp_path / "s.fits")
    # same reading logic as analysis/scripts/locate_telluric_lines.py
    hdul = fits.open(tmp_path / "s.fits")
    orders = set(int(k[0:2]) for k in hdul[1].data.dtype.names)
    parts = [pd.DataFrame({"wavelength": hdul[c].data[f"0{n}_01_WL"], "flux": hdul[c].data[f"0{n}_01_SPEC"]})
             for c in (1, 2, 3) for n in orders]
    df = pd.concat(parts, ignore_index=True).sort_values("wavelength")
    assert len(df) == 99 and df["flux"].notna().all()
    assert np.allclose(df["wavelength"], np.delete(wl, 5))


def test_all_rows_file_not_counted_as_planet_spectrum(tmp_path):
    d = ProjectLayout(tmp_path).observation("n")
    d.root.mkdir()
    (d.root / "postavg_spectra_all_rows_bgsub_nomodel.dat").touch()
    assert d.spectra() == [] and d.all_rows.exists()
    (d.root / "postavg_planet_spectrum_bgsub_nomodel_0.dat").touch()
    assert len(d.spectra()) == 1


def test_crires_lm_uses_rawdataset_api(tmp_path, monkeypatch):
    """The reducer must go through RawDataset/CRIRESLMAdapter, with env set during reduce()."""
    import os, sys, types
    from sothis.stages import reduce
    seen = {}

    class FakeAdapter:
        def __init__(self, data_dir=None):
            seen["data_dir"] = data_dir

    class FakeRaw:
        name = "2022-04-11_M4368"
        def __init__(self, path):
            seen["path"] = path
        def set_adapter(self, a):
            seen["adapter"] = a
        def reduce(self):
            seen["backend"] = os.environ.get("MOLECFIT_BACKEND")
            seen["wlc"] = os.environ.get("MF_WLC_MAX")

    monkeypatch.setitem(sys.modules, "sothis.datasets", types.SimpleNamespace(RawDataset=FakeRaw))
    monkeypatch.setitem(sys.modules, "sothis.adapters.crires_lm",
                        types.SimpleNamespace(CRIRESLMAdapter=FakeAdapter))
    monkeypatch.delenv("MF_WLC_MAX", raising=False)
    (tmp_path / "eso").mkdir()
    cfg = Config.load(write_cfg(tmp_path, observations=[{"raw": "eso", "name": "2022-04-11_M4368", "setting": "M4368", "exposure_time": 20}]))
    reduce.run_stage(cfg)
    assert seen["data_dir"] == cfg.project and seen["path"] == tmp_path / "eso"
    assert (seen["backend"], seen["wlc"]) == ("auto", "0.03")
    assert "MF_WLC_MAX" not in os.environ          # restored afterwards


# -- analyse (CCF chain) ---------------------------------------------------

MODEL = "prt-flux_wl-2800nm-4800nm_species-H2O_vmr-1.00e-04_temp-1700K_rad-1.65_logg-4.18_kIR-5.0e-03_planet-betPicb.csv"


def test_analyse_config_forms(tmp_path):
    (tmp_path / "m.csv").touch()
    cfg = Config.load(write_cfg(tmp_path, analyse={
        "models": ["m.csv", {"species": ["CO", "H2O"], "vmr": [1e-4, "1e-3"]}],
        "model_options": {"wl_range": [2800, 4800], "star_file": "star.dat"},
        "ccf_options": {"vel_linspace": [-300, 300, 601]},
    }))
    a = cfg.analyse
    assert a.models[0].file == tmp_path / "m.csv"
    assert (a.models[1].species, a.models[1].vmr) == (["CO", "H2O"], ["0.0001", "1e-3"])
    assert a.model_options["star_file"] == tmp_path / "star.dat"
    assert analyse.fancy("vel_linspace", [-300, 300, 601]) == "--vel_linspace=-300,300,601"
    assert analyse.fancy("show", False) == "--show=0"


def test_analyse_old_keys_still_load(tmp_path):
    cfg = Config.load(write_cfg(tmp_path, analyse={
        "spectrum": "x.dat", "reference_model": "ref.csv", "star_spectrum": "s.dat", "species": ["CH4"]}))
    assert cfg.analyse.models[0].file == tmp_path / "ref.csv"
    assert cfg.analyse.model_options["star_file"] == tmp_path / "s.dat"
    assert len(cfg.analyse.notes) == 4


def test_analyse_unknown_option_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="ccf_options"):
        Config.load(write_cfg(tmp_path, analyse={"ccf_options": {"subtract": [1]}}))


@pytest.mark.parametrize("over,modes", [
    ({}, ["all_rows"]),
    ({"extract": {"extraction": "planets"}}, ["planets"]),
    ({"extract": {"extraction": "all_rows"}}, ["all_rows"]),
    ({"extract": {"extraction": "both"}, "analyse": {"spectra": "planets"}}, ["planets"]),
    ({"reduce": {"reducer": "pycrires"}, "pycrires": {"extraction": "both"}}, ["planets", "all_rows"]),
])
def test_analysis_follows_extraction(tmp_path, over, modes):
    assert Config.load(write_cfg(tmp_path, **over)).analysis_modes() == modes


def _fake_scripts(calls):
    """Stand-in for runner.run: record the call and write what the script would write."""
    def fake(cmd, **kw):
        script = Path(cmd[1]).stem
        args = dict(a[2:].split("=", 1) for a in cmd[2:])
        calls.append((script, args))
        f = Path(args.get("f", "."))
        if script == "preprocess_data_rows":
            f.with_name(f.stem + "_preprocessed.csv").write_text("x\n")
        elif script == "merge_observations_rows":
            import pandas as pd
            out = f.parent.parent / f.name.replace(".csv", "_allspectra.parquet")
            pd.DataFrame({"a": [1.0]}).to_parquet(out)
        elif script == "weighted_ccf_refactored":
            f.with_suffix(".ccf").write_text("velocity,ccf,anti_ccf\n")
        elif script == "weighted_ccf_map":
            (f.parent / "ccf_map").mkdir(exist_ok=True)
            (f.parent / "ccf_map" / "detection_map.npz").write_text("")
            (f.parent / "ccf_map" / "detection_map.png").write_text("")
        elif script == "plot":
            Path(kw["env"]["SOTHIS_PLOTS"], f.stem + ".png").write_text("")
        elif script == "create_model_prt":
            Path(args["f"], MODEL).write_text("")
    return fake


def _extracted_night(cfg, name):
    d = ProjectLayout(cfg.project).observation(name)
    d.root.mkdir(parents=True)
    for n in ("postavg_planet_spectrum_bgsub_nomodel_0.dat",
              "postavg_planet_spectrum_bgsub_anti_nomodel_0.dat",
              "postavg_spectra_all_rows_bgsub_nomodel.dat"):
        (d.root / n).write_text("1 2 3 4\n")
    return d


def _fake_steps(monkeypatch, calls):
    """Stand-ins for the in-process preprocess and merge functions."""
    from sothis.analysis import merge, preprocess

    def fake_pre(path, opts=None, star_folder=None, cut_telluric=False, subtract_star=False, corrections=None, scatter_errors=False, bad_orders=None):
        calls.append(("preprocess", {"f": str(path), "cut_telluric": cut_telluric}))
        out = preprocess.output_path(path)
        out.write_text("x\n")
        return out

    def fake_merge(spectra_dir, csv_name, planet, frame="planet", chunk_gap=1000, write_csv=False, observations=None):
        calls.append(("merge", {"f": csv_name, "planet": planet, "frame": frame, "csv": write_csv,
                                "nights": observations}))
        import pandas as pd
        out = merge.merged_path(spectra_dir, csv_name)
        pd.DataFrame({"a": [1.0]}).to_parquet(out)
        if write_csv:
            merge.merged_path(spectra_dir, csv_name, ".csv").write_text("a\n1\n")
        return out

    def fake_map(merged, model, dest, planet, frame, show, **kw):
        calls.append(("ccf_map", {"f": str(merged), "model": str(model), "frame": frame, "planet": planet,
                                  "workers": kw["workers"]}))
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "detection_map.npz").write_text("")
        (Path(dest) / "detection_map.png").write_text("")

    def fake_plot(ccf, png, title="", show=False):
        calls.append(("plot", {"f": str(ccf), "title": title}))
        Path(png).write_text("")

    import sys, types
    from sothis.analysis import plot
    monkeypatch.setitem(sys.modules, "sothis.analysis.ccf_map", types.SimpleNamespace(run_ccf_map=fake_map))
    monkeypatch.setattr(preprocess, "preprocess_file", fake_pre)
    monkeypatch.setattr(merge, "merge_folder", fake_merge)
    monkeypatch.setattr(plot, "plot_ccf", fake_plot)


def test_analyse_runs_both_extractions(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    cfg = Config.load(write_cfg(
        tmp_path,
        observations=[{"name": "2022-04-11_M4368"}, {"name": "2022-04-05_M4368"}],
        extract={"extraction": "both"},
        analyse={"models": [{"species": ["H2O"], "vmr": [1e-4]}],
                 "model_options": {"wl_range": [2800, 4800]}},
    ))
    for n in ("2022-04-11_M4368", "2022-04-05_M4368"):
        _extracted_night(cfg, n)
    calls = []
    monkeypatch.setattr(analyse, "run", _fake_scripts(calls))
    _fake_steps(monkeypatch, calls)
    analyse.run_stage(cfg)
    steps = [c[0] for c in calls]
    assert steps.count("preprocess") == 6          # 3 files x 2 nights
    assert steps.count("merge") == 3               # one per file name
    assert "locate_telluric_lines" not in steps    # cut_tellurics off by default
    merges = {a["f"]: a for s, a in calls if s == "merge"}
    assert all(a["planet"] == "bet Pic b" and sorted(a["nights"]) == ["2022-04-05_M4368", "2022-04-11_M4368"]
               for a in merges.values())
    rows = merges["postavg_spectra_all_rows_bgsub_nomodel_preprocessed.csv"]
    planet = merges["postavg_planet_spectrum_bgsub_nomodel_0_preprocessed.csv"]
    assert (rows["frame"], rows["csv"]) == ("system", False)
    assert (planet["frame"], planet["csv"]) == ("planet", True)
    ccf = [a for s, a in calls if s == "weighted_ccf_refactored"]
    assert len(ccf) == 1 and "_anti_" not in ccf[0]["f"] and ccf[0]["f"].endswith(".csv")
    assert ccf[0]["model"].endswith(MODEL)
    cmap = [a for s, a in calls if s == "ccf_map"]
    assert len(cmap) == 1 and cmap[0]["f"].endswith("all_rows_bgsub_nomodel_preprocessed_allspectra.parquet")
    assert (cmap[0]["frame"], cmap[0]["workers"]) == ("system", 0)
    res = cfg.project / "results"
    assert (cfg.project / "plots" / "ccf_map_betPicb_H2O_1.00e-04.png").exists()
    assert (res / "postavg_planet_spectrum_bgsub_nomodel_0_H2O_1.00e-04.ccf").exists()
    assert (res / "ccf_map_betPicb_H2O_1.00e-04" / "detection_map.npz").exists()
    assert [(a["f"], a["title"]) for s, a in calls if s == "plot"] == [
        (str(res / "postavg_planet_spectrum_bgsub_nomodel_0_H2O_1.00e-04.ccf"), "H2O")]
    # a second run finds everything done
    calls.clear()
    analyse.run_stage(cfg)
    assert calls == []


def test_analyse_tellurics_flag(tmp_path, monkeypatch):
    cfg = Config.load(write_cfg(tmp_path, analyse={"cut_tellurics": True}, extract={"extraction": "planets"}))
    d = _extracted_night(cfg, "2022-04-05_M4368")
    d.extr.mkdir()
    (d.extr / "cr2res_obs_nodding_extracted_combined.fits").touch()
    calls = []
    monkeypatch.setattr(analyse, "run", _fake_scripts(calls))
    _fake_steps(monkeypatch, calls)
    analyse.run_stage(cfg, steps=["collect", "tellurics", "preprocess"])
    assert calls[0][0] == "locate_telluric_lines"
    pre = [a for s, a in calls if s == "preprocess"]
    assert len(pre) == 2 and all(a["cut_telluric"] is True for a in pre)


def test_analyse_needs_a_model(tmp_path, monkeypatch):
    cfg = Config.load(write_cfg(tmp_path))
    with pytest.raises(Exception, match="analyse: models"):
        analyse.Analysis(cfg).ccf(False)


def test_exotic_species_need_h2o_weights(tmp_path):
    cfg = Config.load(write_cfg(tmp_path))
    an = analyse.Analysis(cfg)
    ch4 = Path(MODEL.replace("H2O", "CH4"))
    with pytest.raises(Exception, match="H2O reference weights"):
        an._exotic_reference(ch4)
    (an.spectra / "weights").mkdir(parents=True)
    (an.spectra / "weights" / "w_dict_H2O_1.00e-04.csv").write_text("w")
    an._exotic_reference(ch4)
    assert (an.spectra / "weights" / "w_dict_ref_H2O.csv").exists()


# -- sothis.analysis (refactored preprocess / merge) --------------------------------

def _fake_dat(path, rows=None, n=3000, seed=0):
    """Synthetic postavg_*.dat: two 'orders' with a gap, optional rho_px column."""
    import numpy as np
    rng = np.random.default_rng(seed)
    wl = np.concatenate([np.linspace(3500, 3530, n // 2), np.linspace(3600, 3630, n // 2)])
    lines = []
    for rho in (rows or [None]):
        flux = 1 + 0.01 * np.sin(wl / 3) + rng.normal(0, 1e-3, wl.size)
        flux[100] = 5.0  # an outlier the clipping must remove
        err = np.full(wl.size, 1e-3)
        for w, f, e in zip(wl, flux, err):
            lines.append(f"{w} {f} {e} 1.0" + ("" if rho is None else f" {rho}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_preprocess_single_and_rows(tmp_path):
    pytest.importorskip("pybaselines")
    import pandas as pd
    from sothis.analysis.preprocess import preprocess_file
    one = preprocess_file(_fake_dat(tmp_path / "2022-04-11_M4368" / "postavg_planet_spectrum_bgsub_nomodel_0.dat"))
    df = pd.read_csv(one)
    assert one.name == "postavg_planet_spectrum_bgsub_nomodel_0_preprocessed.csv"
    assert list(df.columns[:5]) == ["wavelength", "flux", "error", "?", "additional_error"]
    assert df["flux"].max() < 2 and "flux.no_baseline" in df
    assert df["wavelength"].min() >= 3500.8 - 1e-9   # chunk ends cropped by 0.8 nm
    rows = preprocess_file(_fake_dat(tmp_path / "2022-04-11_M4368" / "postavg_spectra_all_rows_bgsub_nomodel.dat",
                                     rows=[-1.0, 0.0, 1.0]))
    assert sorted(pd.read_csv(rows)["rho_px"].unique()) == [-1.0, 0.0, 1.0]


def test_merge_labels_and_chunks(tmp_path):
    pytest.importorskip("pybaselines")
    pytest.importorskip("pyarrow")
    import pandas as pd
    from sothis.analysis.merge import merge_folder
    from sothis.analysis.preprocess import preprocess_file
    for night in ("2022-04-11_M4368", "2022-04-05_M4368"):
        preprocess_file(_fake_dat(tmp_path / night / "postavg_spectra_all_rows_bgsub_nomodel.dat", rows=[-1.0, 1.0]))
        preprocess_file(_fake_dat(tmp_path / night / "postavg_planet_spectrum_bgsub_nomodel_0.dat"))
    out = merge_folder(tmp_path, "postavg_spectra_all_rows_bgsub_nomodel_preprocessed.csv", planet="None")
    cols = pd.read_parquet(out).columns
    assert "2022-04-11_M4368_row-1_1.wavelength" in cols and "2022-04-05_M4368_row1_2.error.smooth" in cols
    assert not any(c.startswith("2022-04-11_M4368_row1_3") for c in cols)   # two orders -> two chunks
    out = merge_folder(tmp_path, "postavg_planet_spectrum_bgsub_nomodel_0_preprocessed.csv", planet=None,
                       write_csv=True, observations=["2022-04-11_M4368"])
    cols = pd.read_csv(out.with_suffix(".csv")).columns
    assert "2022-04-11_M4368_1.flux.no_baseline" in cols and not any("2022-04-05" in c for c in cols)


def test_plot_ccf(tmp_path):
    pytest.importorskip("matplotlib")
    import numpy as np
    import pandas as pd
    from sothis.analysis.plot import ccf_in_snr, plot_ccf
    v = np.linspace(-300, 300, 601)
    ccf = pd.DataFrame({"velocity": v, "ccf": np.exp(-((v - 20) / 5) ** 2), "anti_ccf": np.sin(v / 7) * 0.1})
    f = tmp_path / "x_H2O_1.00e-04.ccf"
    ccf.to_csv(f, index=False)
    snr, anti, peak = ccf_in_snr(ccf)
    assert peak == 20 and np.isclose(np.std(anti[np.abs(v) > 100], ddof=1), 1)
    assert plot_ccf(f, tmp_path / "x.png", title="H2O").stat().st_size > 1000


def test_fix_asks_once_and_rejects_bad_choice(monkeypatch):
    from sothis.adapters.crires_lm.validator import _ask_choice
    monkeypatch.setattr("builtins.input", lambda _: "2")
    assert _ask_choice("pick: ", 3) == 2
    for bad in ("0", "4", "x", ""):
        monkeypatch.setattr("builtins.input", lambda _, b=bad: b)
        with pytest.raises(ValueError):
            _ask_choice("pick: ", 3)


def test_rawdataset_seeing():
    from astropy.io.fits import Header
    from sothis.datasets.rawdataset import RawDataset
    from sothis.datasets.rawfile import RawFile

    def frame(seeing):
        h = Header()
        h["HIERARCH ESO DPR TYPE"] = "OBJECT"
        h["OBJECT"] = "bet Pic"
        if seeing is not None:
            h["HIERARCH ESO TEL IA FWHM"] = seeing
        return RawFile(path=Path("x.fits"), header=h)

    ds = RawDataset.__new__(RawDataset)
    ds.files = [frame(0.6), frame(0.8), frame(None)]
    assert ds.seeing == pytest.approx(0.7)
    ds.files = [frame(None)]
    assert ds.seeing is None


def test_pycrires_defaults_without_modes(tmp_path):
    from sothis.adapters.pycrires.reducer import extraction_for, planets_for
    cfg = Config.load(write_cfg(tmp_path, reduce={"reducer": "pycrires"}))
    assert extraction_for(cfg) == "all_rows" and planets_for(cfg) == []
    cfg = Config.load(write_cfg(tmp_path, reduce={"reducer": "pycrires"}, extract={"extraction": "planets"}))
    assert extraction_for(cfg) == "planets" and planets_for(cfg) == ["betapicb"]


def test_rotational_broadening_matches_analytic_kernel():
    pytest.importorskip("PyAstronomy")
    import sys
    import numpy as np
    sys.path.insert(0, str(PKG / "analysis" / "utils"))
    from rotational_broadening import rotational_broadening
    w = np.exp(np.linspace(np.log(2990), np.log(3010), 40000))
    f = 1 - 0.5 * np.exp(-0.5 * ((w - 3000) / 0.002) ** 2)
    b = rotational_broadening(w, f, epsilon=0.81, vsini=20.0)
    ew = 0.5 * 0.002 * np.sqrt(2 * np.pi)
    vl = 20.0 / 299792.458 * 3000
    peak = (2 * (1 - 0.81) + np.pi / 2 * 0.81) / (np.pi * vl * (1 - 0.81 / 3))
    assert np.trapezoid(1 - b, w) == pytest.approx(ew, rel=1e-3)
    assert (1 - b).max() == pytest.approx(ew * peak, rel=0.03)
    assert np.array_equal(rotational_broadening(w, f, vsini=0), f)


def test_models_follow_their_planet_tag(tmp_path):
    assert analyse.model_planet(Path("prt-flux_species-H2O_vmr-1e-4_planet-b.csv")) == "b"
    assert analyse.model_planet(Path("prt-flux_species-H2O_vmr-1e-4_planet-betPicc.csv")) == "betPicc"
    assert analyse.model_planet(Path("my_model.csv")) is None
    assert analyse.planet_matches("b", "bet Pic b")
    assert analyse.planet_matches("betPicb", "bet Pic b")
    assert not analyse.planet_matches("b", "bet Pic c")
    assert analyse.planet_matches(None, "bet Pic c")


def test_all_rows_skip_matches_names_and_bands():
    assert analyse._skipped("2025-09-30_K2148", ["K"])
    assert analyse._skipped("2025-09-30_K2148", ["2025-09-30_K2148"])
    assert not analyse._skipped("2025-09-30_L3412", ["K"])
