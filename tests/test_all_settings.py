"""data/all_settings.yaml: no setting may be missing from it, and its values must be the real defaults."""

import dataclasses
import re

import pytest

from sothis import cli, config, orbit
from sothis.adapters.hirise import reducer as hirise
from sothis.adapters.pycrires import reducer as pycrires
from sothis.adapters.pycrires import worker
from sothis.retrieval import retrieve

TEXT = cli.ALL_SETTINGS.read_text()


def section(name: str) -> set[str]:
    """Keys below top-level ``name``, commented alternatives included."""
    body = re.search(rf"^{name}:.*?\n(.*?)(?=^\w|\Z)", TEXT, re.S | re.M).group(1)
    return set(re.findall(r"^\s+(?:- |# {1,5}(?:- )?)?(\w+): ", body + " ", re.M)) | set(
        re.findall(r"^\s+(?:# )?(\w+):\s*(?:#.*)?$", body, re.M))


def fields(kls) -> set[str]:
    return {f.name for f in dataclasses.fields(kls)}


@pytest.mark.parametrize("name, wanted", [
    ("target", {"name", "planets", "systemic_velocity", "orbits"} | orbit.KEYS),
    ("observations", fields(config.Observation)),
    ("reduce", fields(config.ReduceConfig)),
    ("pycrires", set(worker.DEFAULTS) | pycrires.LOCAL_KEYS),
    ("hirise", hirise.KNOWN),
    ("extract", fields(config.ExtractConfig)),
    ("analyse", fields(config.AnalyseConfig) - {"notes"} | fields(config.ModelSpec) | fields(config.SubtractConfig)
     | {*config.PREPROCESS_OPTIONS, *config.MERGE_OPTIONS, *config.MODEL_OPTIONS, *config.CCF_OPTIONS}),
    ("retrieve", fields(config.RetrieveConfig) | set(retrieve.PRIORS) | set(retrieve.CLOUD_PRIORS)
     | {k for p in retrieve.PROFILES.values() for k in p}),
])
def test_every_setting_is_listed(name, wanted):
    assert wanted <= section(name), f"missing in all_settings.yaml: {sorted(wanted - section(name))}"


def test_values_are_the_defaults():
    cfg = config.Config.load(cli.ALL_SETTINGS)
    assert dataclasses.asdict(cfg.reduce) == dataclasses.asdict(config.ReduceConfig())
    plain = config.Config.from_dict({"target": "bet Pic", "project": "x"}, cli.ALL_SETTINGS.parent)
    assert cfg.extract == plain.extract and (cfg.systemic_velocity, cfg.orbits) == (plain.systemic_velocity, plain.orbits)
    options = {"models", "model_options", "preprocess_options", "merge_options", "ccf_options"}
    for f in fields(config.AnalyseConfig) - options:
        assert getattr(cfg.analyse, f) == getattr(plain.analyse, f), f
    for f in fields(config.RetrieveConfig) - {"priors"}:
        assert getattr(cfg.retrieve, f) == getattr(plain.retrieve, f), f
    given = cfg.extra["pycrires"]
    assert {k: given[k] for k in worker.DEFAULTS if k != "extraction"} == {
        k: v for k, v in worker.DEFAULTS.items() if k != "extraction"}


def test_priors_are_the_defaults():
    r = config.Config.load(cli.ALL_SETTINGS).retrieve
    base = {"species": r.species, "clouds": False}
    assert (retrieve.parameter_ranges({**base, "profile": "nodes", "priors": r.priors})
            == retrieve.parameter_ranges({**base, "profile": "nodes"}))
    for name, (low, high) in {**retrieve.PROFILES["gradients"], **retrieve.PROFILES["eddington"], **retrieve.CLOUD_PRIORS,
                              **retrieve.CLOUD_SLOPE_PRIOR}.items():
        got = re.search(rf"# {name}: \[(\S+), (\S+)\]", TEXT)
        assert (float(got[1]), float(got[2])) == (low, high), name


def test_init_all(tmp_path):
    assert cli.main(["init", str(tmp_path / "a.yaml"), "--all"]) == 0
    assert (tmp_path / "a.yaml").read_text() == TEXT


def test_misspelled_section_is_refused():
    raw = {"target": "bet Pic", "project": "x"}
    with pytest.raises(config.ConfigError, match="unknown sections.*retreive"):
        config.Config.from_dict({**raw, "retreive": {}}, cli.ALL_SETTINGS.parent)
    assert set(config.Config.from_dict({**raw, "pycrires": {}, "hirise": {}}, cli.ALL_SETTINGS.parent).extra) == {
        "pycrires", "hirise"}
