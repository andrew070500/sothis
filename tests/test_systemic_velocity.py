"""target.systemic_velocity: 20.5 km/s for beta Pic without the setting, required for any other star."""
import importlib.util
import os
import sys
import types

import pytest
import yaml
from astropy.coordinates import EarthLocation

from sothis import cli, systemic
from sothis.analysis._paths import ANALYSIS
from sothis.config import Config, ConfigError
from sothis.stages import analyse


def config(tmp_path, **target):
    return Config.from_dict({"target": target, "project": str(tmp_path / "p"), "observations": [{"name": "2022-04-05_M4368"}]}, base=tmp_path)


@pytest.mark.parametrize("name", ["bet Pic", "beta Pic", "Beta Pictoris", "β Pic", "HD 39060", "bet Pic b", "betapicc"])
def test_beta_pic_default(name):
    assert systemic.systemic_velocity(name) == 20.5


@pytest.mark.parametrize("name", ["bet Pic B2", "HD 390601", "AB Pic b", "bet Pictoris x9", "Pic"])
def test_other_names_are_not_beta_pic(name):
    assert not systemic.is_beta_pic(name)


def test_setting_overrides(tmp_path):
    assert config(tmp_path, name="bet Pic").systemic_velocity == 20.5
    assert config(tmp_path, name="bet Pic", systemic_velocity=19).systemic_velocity == 19
    assert config(tmp_path, name="AB Pic", systemic_velocity=0).systemic_velocity == 0  # zero is a value
    assert config(tmp_path, name="AB Pic", systemic_velocity=-7.5).systemic_velocity == -7.5


def test_other_star_stops(tmp_path, capsys, caplog):
    with pytest.raises(ConfigError, match="AB Pic.*systemic_velocity"):
        config(tmp_path, name="AB Pic")
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump({"target": {"name": "AB Pic"}, "project": "p", "observations": []}))
    assert cli.main(["check", str(path)]) != 0
    out = capsys.readouterr()
    assert "systemic_velocity" in out.out + out.err + caplog.text


@pytest.mark.parametrize("value", ["fast", True, float("nan"), [1]])
def test_wrong_value(tmp_path, value):
    with pytest.raises(ConfigError, match="systemic_velocity"):
        config(tmp_path, name="AB Pic", systemic_velocity=value)


def test_analysis_uses_it(tmp_path, monkeypatch):
    """In this process (merge, maps) and in the scripts it starts (CCF)."""
    monkeypatch.setenv(systemic.ENV, "0")
    a = analyse.Analysis(config(tmp_path, name="AB Pic", systemic_velocity=-7.5))
    assert float(a.env[systemic.ENV]) == float(os.environ[systemic.ENV]) == -7.5


def test_velocity_class(monkeypatch):
    name = "petitRADTRANS"
    planet = types.SimpleNamespace(
        name="x", orbital_period=8e8, orbit_semi_major_axis=1.5e14, orbital_eccentricity=0.1, orbital_inclination=89.0,
        epoch_of_periastron=2.1e11, argument_of_periastron=20.0, ra=86.8, dec=-51.1, mass=2e31, star_mass=3.5e33)
    for module, attributes in ((name, {}), (name + ".planet", {"Planet": types.SimpleNamespace(get=lambda n: planet)}),
                               (name + ".physical_constants", {"r_jup": 7e9})):
        fake = types.ModuleType(module)
        fake.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module, fake)
    monkeypatch.setitem(sys.modules, "utils", types.SimpleNamespace(Task=None, Message=None, cstr=None))
    paranal = EarthLocation.from_geodetic(-70.4, -24.6, 2635)
    monkeypatch.setattr(EarthLocation, "of_site", staticmethod(lambda site: paranal))  # no download
    spec = importlib.util.spec_from_file_location("velocity_under_test", ANALYSIS / "utils" / "velocity_correction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    get = lambda p: module.Velocity.get(p, "2022-04-05")  # noqa: E731
    monkeypatch.delenv(systemic.ENV, raising=False)
    default = get("bet Pic b")
    assert default["vrad_betapic"] == 20.5
    with pytest.raises(ValueError, match="systemic_velocity"):
        get("AB Pic b")
    monkeypatch.setenv(systemic.ENV, "-7.5")
    other = get("AB Pic b")
    assert other["vrad_betapic"] == -7.5
    star = lambda v: v["vrad_tot"] - v["vrad_planet"]  # noqa: E731  (the two planets have different orbits)
    assert star(other) - star(default) == pytest.approx(-28)
