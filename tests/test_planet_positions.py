"""Positions of planets that whereistheplanet does not know (beta Pic d)."""
import pytest

from sothis.extraction.planet_positions import ASTROMETRY, signed_separation


def test_other_planets_left_to_whereistheplanet():
    assert signed_separation("betapicb", "2025-09-29") is None


def test_betapic_d_on_the_other_side_and_close_to_the_measurements():
    for day, sep, err, _ in ASTROMETRY["betapicd"]:
        assert abs(signed_separation("betapicd", day) + sep) < 2 * err


def test_no_extrapolation():
    with pytest.raises(ValueError):
        signed_separation("betapicd", "2010-01-01")
