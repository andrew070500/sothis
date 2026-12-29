"""Orbit of the planets: whole, from one paper, and with a known sign, whatever the archive says today."""
import importlib.util
import json
import os
import sys
import types

import pytest
from astropy.coordinates import EarthLocation

from sothis import orbit, systemic
from sothis.analysis._paths import ANALYSIS
from sothis.config import Config, ConfigError
from sothis.stages import analyse

MINE = {"period": 8000, "eccentricity": 0.1, "inclination": 89, "argument_of_periastron": 20, "omega_of": "star",
        "periastron_time": 2456656, "star_mass": 1.8, "planet_mass": 9}


def config(tmp_path, **target):
    return Config.from_dict({"target": {"name": "bet Pic", **target}, "project": str(tmp_path / "p")}, base=tmp_path)


@pytest.fixture
def velocity(monkeypatch):
    """velocity(planet, date, omega in the archive) -> km/s relative to the star, with a made-up archive."""
    archive = types.SimpleNamespace(
        name="x", orbital_period=8617.5 * 86400, orbit_semi_major_axis=1.5e14, orbital_eccentricity=0.1, orbital_inclination=89.0,
        epoch_of_periastron=2448022.3 * 86400, argument_of_periastron=0.0, ra=86.8, dec=-51.1, mass=1.7e31, star_mass=3.5e33)
    for module, attributes in (("petitRADTRANS", {}), ("petitRADTRANS.planet", {"Planet": types.SimpleNamespace(get=lambda n: archive)}),
                               ("petitRADTRANS.physical_constants", {"r_jup": 7e9})):
        fake = types.ModuleType(module)
        fake.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, module, fake)
    monkeypatch.setitem(sys.modules, "utils", types.SimpleNamespace(Task=None, Message=None, cstr=None))
    paranal = EarthLocation.from_geodetic(-70.4, -24.6, 2635)
    monkeypatch.setattr(EarthLocation, "of_site", staticmethod(lambda site: paranal))
    monkeypatch.setenv(systemic.ENV, "0")
    monkeypatch.delenv(orbit.ENV, raising=False)
    spec = importlib.util.spec_from_file_location("velocity_under_test", ANALYSIS / "utils" / "velocity_correction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def get(planet, date, omega=197.0):
        archive.argument_of_periastron = omega
        return module.Velocity.get(planet, date)["vrad_planet"]
    return get


@pytest.mark.parametrize("omega", [197.0, 23.7])
def test_beta_pic_b_does_not_depend_on_the_archive(velocity, omega, caplog):
    for name in ("bet Pic b", "beta Pictoris b"):
        assert velocity(name, "2021-11-11", omega) == pytest.approx(9.6, abs=0.1)
    # Landman et al. 2024 measured +11.9 km/s with 0.8 km/s error on that night: moving away
    assert not caplog.records


def test_other_planets_warn_once_and_can_be_set(velocity, monkeypatch, caplog):
    first, flipped = velocity("AB Pic b", "2021-11-11", 197.0), velocity("AB Pic b", "2021-11-11", 17.0)
    assert first == pytest.approx(-flipped) and abs(first) > 5  # the archive decides the sign
    assert len(caplog.records) == 1 and "target: orbits:" in caplog.text
    velocities = []
    for whose, angle in (("star", 20), ("planet", 200), ("planet", 20)):
        monkeypatch.setenv(orbit.ENV, json.dumps({"AB Pic b": {**MINE, "omega_of": whose, "argument_of_periastron": angle}}))
        velocities.append(velocity("AB Pic b", "2021-11-11"))
    assert velocities[0] == pytest.approx(velocities[1]) == pytest.approx(-velocities[2])


def test_setting_wins_and_reaches_the_analysis(tmp_path, monkeypatch):
    monkeypatch.setenv(orbit.ENV, "{}")
    a = analyse.Analysis(config(tmp_path, orbits={"beta Pic b": MINE}))
    assert a.env[orbit.ENV] == os.environ[orbit.ENV]
    assert orbit.find("bet Pic b", os.environ[orbit.ENV])["argument_of_periastron"] == 200
    assert orbit.find("bet Pic c", os.environ[orbit.ENV])["argument_of_periastron"] == 66
    assert orbit.find("bet Pic d") is None and orbit.find("AB Pic b") is None


@pytest.mark.parametrize("change, message", [
    ({"omega_of": None}, "missing.*omega_of"), ({"omega_of": "both"}, "planet or star"), ({"periastron": 3}, "unknown keys"),
    ({"periastron_time": 56656}, "not MJD"), ({"eccentricity": 1.2}, "eccentricity"), ({"period": "long"}, "number"),
])
def test_wrong_orbit_stops(tmp_path, change, message):
    with pytest.raises(ConfigError, match=message):
        config(tmp_path, orbits={"bet Pic d": {**MINE, **change}})


def test_misspelled_target_key_stops(tmp_path):
    with pytest.raises(ConfigError, match="'target': unknown keys.*systemic_velocty"):
        config(tmp_path, systemic_velocty=3)


def test_future_periastron_gives_no_date_warning(velocity, recwarn):
    velocity("bet Pic b", "2021-11-11")  # b's periastron is in 2037
    assert not [w for w in recwarn if "dubious year" in str(w.message)]
    velocity("bet Pic b", "2045-01-01")  # a wrong date of an observation still warns
    assert [w for w in recwarn if "dubious year" in str(w.message)]
