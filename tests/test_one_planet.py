"""Several planets extracted, one analysed: merge keeps all, the steps after it take the chosen one."""
import logging

import pytest
from test_cli import _extracted_night, _fake_scripts, _fake_steps

from sothis import cli
from sothis.config import Config, ConfigError
from sothis.runner import StepFailed
from sothis.stages import analyse

NIGHTS = ("2022-04-05_M4368", "2022-04-11_M4368")
THREE = ["betapicb", "betapicc", "betapicd"]


def config(tmp_path, target=None, extract=None, **options):
    models = []
    for p in "bcd":
        f = tmp_path / f"prt-flux_species-H2O_vmr-1.00e-04_planet-{p}.csv"
        f.write_text("")
        models.append(str(f))
    return Config.from_dict({
        "target": {"name": "bet Pic", **(target or {})}, "project": str(tmp_path / "p"),
        "observations": [{"name": n} for n in NIGHTS],
        "extract": {"extraction": "planets", "planets": THREE, **(extract or {})},
        "analyse": {"models": models, **options}}, base=tmp_path)


def extracted(cfg, planets=3):
    for night in NIGHTS:
        d = _extracted_night(cfg, night)
        for i in range(1, planets):
            for anti in ("", "anti_"):
                (d.root / f"postavg_planet_spectrum_bgsub_{anti}nomodel_{i}.dat").write_text("1 2 3 4\n")


@pytest.fixture
def calls(monkeypatch):
    made = []
    monkeypatch.setattr(analyse, "run", _fake_scripts(made))
    _fake_steps(monkeypatch, made)
    return made


def ccfs(calls):
    return [(a["f"].split("nomodel_")[1][0], a["planet"]) for s, a in calls if s == "weighted_ccf_refactored"]


def merges(calls):
    return {(a["f"].split("nomodel_")[1][0], a["planet"]) for s, a in calls if s == "merge"}


def test_config_naming_only_b_runs_with_three_extracted(tmp_path, calls):
    cfg = config(tmp_path)
    extracted(cfg)
    analyse.run_stage(cfg)
    assert merges(calls) == {("0", "bet Pic b"), ("1", "bet Pic c"), ("2", "bet Pic d")}
    assert ccfs(calls) == [("0", "bet Pic b")]


@pytest.mark.parametrize("target", [{}, {"planets": ["b", "c", "d"]}])
@pytest.mark.parametrize("name", ["c", "bet Pic c", "betapicc"])
def test_c_keeps_its_file_and_its_name(tmp_path, calls, target, name):
    cfg = config(tmp_path, target, planet=name)
    extracted(cfg)
    analyse.run_stage(cfg)
    assert ccfs(calls) == [("1", "bet Pic c")]
    assert [a["f"].split("nomodel_")[1][0] for s, a in calls if s == "plot"] == ["1"]
    assert analyse.Analysis(cfg)._wip_name("bet Pic c") == "betapicc"
    calls.clear()  # another planet next: nothing is merged again, and c's results stay
    cfg.analyse.planet = "b"
    analyse.run_stage(cfg)
    assert merges(calls) == set() and ccfs(calls) == [("0", "bet Pic b")]
    assert [a["f"].split("nomodel_")[1][0] for s, a in calls if s == "plot"] == ["0"]


def test_all_named_planets_by_default(tmp_path, calls):
    cfg = config(tmp_path, {"planets": ["b", "c", "d"]})
    extracted(cfg)
    analyse.run_stage(cfg)
    assert ccfs(calls) == [("0", "bet Pic b"), ("1", "bet Pic c"), ("2", "bet Pic d")]


def test_planet_that_cannot_be_merged_stops_only_its_own_analysis(tmp_path, calls, monkeypatch, caplog):
    from sothis.analysis import merge
    works = merge.merge_folder

    def no_orbit_for_d(spectra, csv_name, planet, *a, **k):
        if planet.endswith("d"):
            raise ValueError("no orbit")
        return works(spectra, csv_name, planet, *a, **k)
    monkeypatch.setattr(merge, "merge_folder", no_orbit_for_d)
    cfg = config(tmp_path)
    extracted(cfg)
    with caplog.at_level(logging.WARNING, "sothis"):
        analyse.run_stage(cfg)
    assert ccfs(calls) == [("0", "bet Pic b")] and "no orbit" in caplog.text
    cfg.analyse.planet = "d"
    with pytest.raises(StepFailed, match="no orbit"):
        analyse.run_stage(cfg)


def test_file_without_any_name_is_left_out(tmp_path, calls, caplog):
    cfg = config(tmp_path, extract={"planets": ["betapicb"]})
    extracted(cfg)
    with caplog.at_level(logging.WARNING, "sothis"):
        analyse.run_stage(cfg)
    assert ccfs(calls) == [("0", "bet Pic b")] and "No planet name for extracted planet 1" in caplog.text


def test_planet_not_extracted_in_every_night(tmp_path, calls):
    cfg = config(tmp_path, planet="c")
    extracted(cfg, planets=1)
    with pytest.raises(StepFailed, match="No spectrum of bet Pic c"):
        analyse.run_stage(cfg)


def test_all_rows_map_only_of_the_chosen_planet(tmp_path, calls):
    pytest.importorskip("pyarrow")
    cfg = config(tmp_path, {"planets": ["b", "c"]}, planet="c", spectra="all_rows", all_rows_frame="planet")
    extracted(cfg)
    analyse.run_stage(cfg)
    assert [a["planet"] for s, a in calls if s in ("merge", "ccf_map")] == ["bet Pic c", "bet Pic c"]
    calls.clear()
    analyse.run_stage(cfg)
    assert calls == []
    cfg.analyse.planet = "b"  # these rows carry the planet's velocity, so they are merged again
    analyse.run_stage(cfg)
    assert [a["planet"] for s, a in calls if s in ("merge", "ccf_map")] == ["bet Pic b", "bet Pic b"]


def test_wrong_choices_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="'e' is not one of"):
        config(tmp_path, planet="e")
    with pytest.raises(ConfigError, match="one planet"):
        config(tmp_path, planet=["b", "c"])
    # c alone in planet_names would give c's name and velocity to b's file
    with pytest.raises(ConfigError, match="'betapicb' is called 'bet Pic c'"):
        config(tmp_path, planet_names=["bet Pic c"], planet="c")


def test_command_line_wins_over_the_config(tmp_path, monkeypatch):
    cfg = config(tmp_path, planet="b")
    seen = []
    monkeypatch.setattr(cli, "_load", lambda args: cfg)
    monkeypatch.setattr(analyse, "run_stage", lambda c, **k: seen.append(c.analyse.planet))
    for extra in ([], ["--planet", "c"]):
        args = cli.build_parser().parse_args(["analyse", "x.yaml", *extra])
        args.func(args)
    assert seen == ["b", "c"]
