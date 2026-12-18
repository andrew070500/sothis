"""Shared policy switches for the CRIRES_LM reducer.

STRICT_DARK_NDIT
    False (default): darks whose DIT matches the flats but whose NDIT does not
    are kept, with a warning (the dark level is per DIT; NDIT only changes the
    noise of the master dark).
    True: such darks are rejected by the validator, removed by fix(), and the
    SOF generator stops with an error, as in the original CRIRES_LM code.
"""

STRICT_DARK_NDIT = False
