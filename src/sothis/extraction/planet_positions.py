"""Projected separation of planets that whereistheplanet does not know yet.

beta Pic d (discovered in 2026): a smooth curve (quadratic in time) through the
published relative astrometry. No orbit fit: only valid inside the time range
of the measurements. Update ``ASTROMETRY`` when new positions are published,
or drop the planet from here once whereistheplanet has it.
"""

from __future__ import annotations

from datetime import date

import numpy as np

# (UT date, separation [mas], uncertainty [mas], position angle [deg])
ASTROMETRY = {
    "betapicd": [
        ("2019-03-11", 719.0, 12.0, 209.6),  # SPHERE, arXiv:2606.23801 Table 1
        ("2020-02-08", 784.0, 15.0, 209.4),  # SPHERE, arXiv:2606.23801 Table 1
        ("2023-03-18", 1012.0, 20.0, 210.4),  # NIRCam, arXiv:2606.23801 Table 1
        ("2025-03-22", 1104.0, 20.0, 211.1),  # NIRCam, arXiv:2606.23801 Table 1
        ("2025-11-28", 1132.2, 20.1, 207.9),  # NIRSpec, arXiv:2606.23789 Table 1
        ("2025-12-03", 1126.9, 3.9, 210.35),  # ERIS, arXiv:2606.23801 Table 1
        ("2026-03-29", 1132.5, 26.7, 207.7),  # NIRSpec, arXiv:2606.23789 Table 1
    ],
}
# The slit offsets are positive towards beta Pic b (north-east). beta Pic d is
# on the other side of the star (south-west), so its offset is negative.
SIDE = {"betapicd": -1}


# whereistheplanet gives the separation without a sign. The slit's positive side is the
# side of beta Pic b (north-east), so a planet of this system whose position angle is
# more than 90 deg away from this value is on the negative side.
POSITIVE_PA = {"betapic": 31.5}  # [deg]


def with_side(planet: str, separation: float, position_angle: float) -> float:
    """``separation``, negative if the planet is on the side of the star opposite to beta Pic b.

    beta Pic c changes side along its orbit. Other systems have no reference
    side here: their separation stays positive.
    """
    for system, positive in POSITIVE_PA.items():
        if planet.lower().startswith(system) and np.cos(np.radians(position_angle - positive)) < 0:
            return -abs(separation)
    return abs(separation)


def _years(day: str) -> float:
    return (date.fromisoformat(day) - date(2023, 1, 1)).days / 365.25


def signed_separation(planet: str, day: str) -> float | None:
    """Separation [mas] on ``day`` (YYYY-MM-DD), negative on the side opposite to beta Pic b.

    None if the planet is not in ``ASTROMETRY`` (use whereistheplanet instead).
    """
    name = planet.lower()
    if name not in ASTROMETRY:
        return None
    t, sep, err = np.array([(_years(d), s, e) for d, s, e, _ in ASTROMETRY[name]]).T
    now = _years(day)
    if not t.min() <= now <= t.max():
        raise ValueError(f"{planet}: no published position around {day}")
    return SIDE[name] * float(np.polyval(np.polyfit(t, sep, 2, w=1 / err), now))
