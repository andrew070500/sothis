"""Systemic (barycentric) radial velocity of the target star."""

from __future__ import annotations

import math

BETA_PIC = 20.5  # km/s
ENV = "SOTHIS_SYSTEMIC_VELOCITY"  # how the setting reaches the analysis scripts
_BETA_PIC_NAMES = ("betpic", "betapic", "betapictoris", "hd39060", "hip27321")


def is_beta_pic(name: str) -> bool:
    """True for beta Pic or one of its planets, by the usual names (``bet Pic``, ``beta Pic b``, ``HD 39060``, ...)."""
    plain = "".join(c for c in str(name).lower().replace("β", "beta") if c.isalnum())
    return plain in _BETA_PIC_NAMES or (plain[-1:] in tuple("bcdefgh") and plain[:-1] in _BETA_PIC_NAMES)


def systemic_velocity(name: str, value=None) -> float:
    """Velocity [km/s] of the star ``name`` (or of the star of planet ``name``).

    ``value`` is the setting ``target: systemic_velocity``. Without it beta Pic has its
    known velocity; any other star raises ValueError.
    """
    if value is None:
        if is_beta_pic(name):
            return BETA_PIC
        raise ValueError(f"The systemic velocity of {name} is not known: set 'target: systemic_velocity:' "
                         "(km/s, positive = moving away from us) in the config")
    try:
        velocity = float("nan") if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        velocity = float("nan")
    if not math.isfinite(velocity):
        raise ValueError(f"'target: systemic_velocity:' must be a number in km/s, not {value!r}")
    return velocity
