"""Positions of planets that whereistheplanet does not know (beta Pic d)."""
import pytest

from sothis.extraction.planet_positions import ASTROMETRY, signed_separation, with_side


def test_other_planets_left_to_whereistheplanet():
    assert signed_separation("betapicb", "2025-09-29") is None


def test_betapic_d_on_the_other_side_and_close_to_the_measurements():
    for day, sep, err, _ in ASTROMETRY["betapicd"]:
        assert abs(signed_separation("betapicd", day) + sep) < 2 * err


def test_no_extrapolation():
    with pytest.raises(ValueError):
        signed_separation("betapicd", "2010-01-01")


@pytest.mark.parametrize("planet, sep, pa, expected", [
    ("betapicb", 500.0, 32.0, 500.0),
    ("betapicc", 100.0, 31.0, 100.0),
    ("betapicc", 100.0, 211.0, -100.0),  # opposite side
    ("betapicc", 10.0, 183.0, -10.0),  # close to the star
    ("hr8799e", 400.0, 300.0, 400.0),  # no reference side
])
def test_side_of_the_star(planet, sep, pa, expected):
    assert with_side(planet, sep, pa) == expected
