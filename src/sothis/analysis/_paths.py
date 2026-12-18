"""Locations of the analysis scripts and their shared ``utils`` package."""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parent
SCRIPTS = ANALYSIS / "scripts"


def velocity_class():
    """utils.velocity_correction.Velocity (imports petitRADTRANS and astroquery)."""
    if str(ANALYSIS) not in sys.path:
        sys.path.insert(0, str(ANALYSIS))
    from utils.velocity_correction import Velocity  # noqa: E402

    return Velocity
