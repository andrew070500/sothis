"""Orbit of a planet for its radial velocity: from the config, or from ``data/orbits.yaml``.

The NASA Exoplanet Archive mixes papers that give the argument of periastron (omega) of the
planet's orbit with papers that give the star's, 180 degrees apart, without saying which.
petitRADTRANS takes every number from the paper with the smallest error, so a new paper can
turn the sign of a planet's velocity around.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from .systemic import _BETA_PIC_NAMES

ENV = "SOTHIS_ORBITS"  # how the setting reaches the analysis scripts (JSON)
NUMBERS = ("period", "eccentricity", "inclination", "argument_of_periastron", "periastron_time", "star_mass", "planet_mass")
KEYS = {*NUMBERS, "omega_of", "reference"}
KNOWN = Path(__file__).parent / "data" / "orbits.yaml"


def plain_name(planet: str) -> str:
    """``bet Pic b``, ``beta Pictoris b``, ``HD 39060 b`` -> one spelling."""
    plain = "".join(c for c in str(planet).lower().replace("β", "beta") if c.isalnum())
    return "betpic" + plain[-1] if plain[:-1] in _BETA_PIC_NAMES else plain


def check(orbits) -> dict[str, dict]:
    """The setting ``target: orbits`` ({planet name: orbit}), checked. Raises ValueError."""
    if not isinstance(orbits or {}, dict):
        raise ValueError("'target: orbits:' must be a list of planets, each with its orbit")
    checked = {}
    for planet, orbit in (orbits or {}).items():
        where = f"'target: orbits: {planet}:'"
        if not isinstance(orbit, dict):
            raise ValueError(f"{where} needs {', '.join(NUMBERS)} and omega_of")
        unknown = sorted(str(k) for k in set(orbit) - KEYS)
        missing = [k for k in (*NUMBERS, "omega_of") if orbit.get(k) is None]
        if unknown or missing:
            raise ValueError(f"{where}: " + "; ".join(
                f"{what} {names}" for what, names in (("unknown keys", unknown), ("missing", missing)) if names)
                + ". Take the whole orbit from one paper")
        if orbit["omega_of"] not in ("planet", "star"):
            raise ValueError(f"{where}: omega_of must be planet or star (whose argument of periastron the paper gives)")
        values = {}
        for key in NUMBERS:
            try:
                values[key] = float("nan") if isinstance(orbit[key], bool) else float(orbit[key])
            except (TypeError, ValueError):
                values[key] = float("nan")
            if not math.isfinite(values[key]):
                raise ValueError(f"{where}: {key} must be a number, not {orbit[key]!r}")
        if not 0 <= values["eccentricity"] < 1 or min(values[k] for k in ("period", "star_mass", "planet_mass")) <= 0:
            raise ValueError(f"{where}: needs 0 <= eccentricity < 1 and period and masses above 0")
        if values["periastron_time"] < 2_000_000:
            raise ValueError(f"{where}: periastron_time must be a full Julian date (24xxxxx), not MJD")
        checked[str(planet)] = {**values, "omega_of": orbit["omega_of"], "reference": str(orbit.get("reference") or "config")}
    return checked


def find(planet: str, setting: str | None = None) -> dict | None:
    """Orbit of ``planet`` with omega of the PLANET's orbit, or None if neither ``setting`` (JSON) nor SOTHIS has one."""
    for orbits in (json.loads(setting or "{}"), yaml.safe_load(KNOWN.read_text())):
        for name, orbit in check(orbits).items():
            if plain_name(name) == plain_name(planet):
                turn = 180 if orbit["omega_of"] == "star" else 0
                return {**orbit, "argument_of_periastron": (orbit["argument_of_periastron"] + turn) % 360, "omega_of": "planet"}
    return None
