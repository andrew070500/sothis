"""Read what SOTHIS needs from ESO FITS headers instead of folder names."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from astropy.io import fits
from astropy.time import Time

KEY_SETTING = "HIERARCH ESO INS WLEN ID"
KEY_DIT = "HIERARCH ESO DET SEQ1 DIT"
KEY_NDIT = "HIERARCH ESO DET NDIT"
KEY_NODPOS = "HIERARCH ESO SEQ NODPOS"
KEY_CATG = "HIERARCH ESO DPR CATG"
KEY_TYPE = "HIERARCH ESO DPR TYPE"
KEY_MODE = "HIERARCH ESO INS MODE"  # HIRISE when CRIRES is fed by the HiRISE fibres


@dataclass(frozen=True)
class FrameInfo:
    """Header values of one raw frame."""
    path: Path
    object: str
    catg: str
    type: str
    setting: str | None
    dit: float | None
    ndit: int | None
    nodpos: str | None
    date_obs: str | None
    mode: str | None = None

    @property
    def is_science(self) -> bool:
        """True for science frames (DPR CATG = SCIENCE)."""
        return self.catg.upper() == "SCIENCE"


def _num(value, kind):
    """Convert ``value`` with ``kind`` (int/float); None if impossible."""
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def read_frame(path: Path) -> FrameInfo:
    """Read the header values SOTHIS needs from one FITS file."""
    h = fits.getheader(path, 0)
    return FrameInfo(
        path=path,
        object=str(h.get("OBJECT", "")).strip(),
        catg=str(h.get(KEY_CATG, "")).strip(),
        type=str(h.get(KEY_TYPE, "")).strip(),
        setting=(str(h[KEY_SETTING]).strip() if KEY_SETTING in h else None),
        dit=_num(h.get(KEY_DIT), float),
        ndit=_num(h.get(KEY_NDIT), int),
        nodpos=(str(h[KEY_NODPOS]).strip() if KEY_NODPOS in h else None),
        date_obs=h.get("DATE-OBS"),
        mode=(str(h[KEY_MODE]).strip().upper() if KEY_MODE in h else None),
    )


def scan_raw(folder: Path) -> list[FrameInfo]:
    """All CRIRES frames in ``folder``, whatever they are called.

    ESO downloads are named CRIRE.<date>.fits; pycrires renames them to
    CRIRES_SPEC_*.fits, so frames are picked by the INSTRUME keyword instead.
    """
    compressed = compressed_frames(folder)
    if compressed:
        raise ValueError(
            f"{folder} holds {len(compressed)} compressed frame(s) (*.fits.Z, as the ESO archive "
            f"delivers them) that esorex cannot read. Decompress them first, e.g.\n"
            f"    cd {folder} && uncompress *.fits.Z      (or: gzip -d *.fits.Z)"
        )
    frames = []
    for p in sorted(folder.glob("*.fits")):
        try:
            if str(fits.getval(p, "INSTRUME", 0)).strip().upper() == "CRIRES":
                frames.append(read_frame(p))
        except (OSError, KeyError):
            continue
    return frames


def compressed_frames(folder: Path) -> list[Path]:
    """``*.fits.Z`` files in ``folder`` without a decompressed ``*.fits`` twin."""
    return [p for p in sorted(folder.glob("*.fits.Z")) if not p.with_suffix("").exists()]


def night_of(date_obs: str) -> str:
    """Folder date: the UT date of the first science frame.

    This is what ``RawDataset.name`` uses, so the CLI and the CRIRES_LM adapter
    agree on folder names (e.g. ``2022-04-11_M4368`` for frames taken from
    00:30 UT on 11 April).
    """
    return Time(date_obs, format="isot", scale="utc").to_datetime().strftime("%Y-%m-%d")


@dataclass(frozen=True)
class ScienceSummary:
    """What the science frames of one observation have in common: setting, target, night, DIT and A/B counts.

    ``nights``: every observing night (UT date of its evening) the frames come from.
    """
    setting: str
    target: str
    night: str
    dit: float | None
    n_a: int
    n_b: int
    hirise: bool = False
    n_frames: int = 0
    nights: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """Observation folder name, ``<night>_<setting>``."""
        return f"{self.night}_{self.setting}"


def summarise_science(frames: list[FrameInfo], setting: str | None = None) -> ScienceSummary:
    """Summarise the science frames (of ``setting``, if given). Raises ValueError if none, or several settings and none chosen."""
    sci = [f for f in frames if f.is_science and (setting is None or f.setting == setting)]
    if not sci:
        raise ValueError("No science frames found" + (f" for setting {setting}" if setting else ""))
    settings = Counter(f.setting for f in sci)
    if setting is None and len(settings) > 1:
        raise ValueError(
            f"Science frames in several settings {dict(settings)}; set 'setting:' for this observation"
        )
    chosen = setting or next(iter(settings))
    targets = Counter(f.object for f in sci)
    dits = Counter(f.dit for f in sci)
    first = min((f.date_obs for f in sci if f.date_obs), default=None)
    if first is None:
        raise ValueError("Science frames have no DATE-OBS")
    hirise = sum(f.mode == "HIRISE" for f in sci)
    if 0 < hirise < len(sci):
        raise ValueError(f"{hirise} of {len(sci)} science frames are HiRISE frames; put them in a folder of their own")
    return ScienceSummary(
        setting=str(chosen),
        target=targets.most_common(1)[0][0],
        night=night_of(first),
        dit=dits.most_common(1)[0][0],
        n_a=sum(f.nodpos == "A" for f in sci),
        n_b=sum(f.nodpos == "B" for f in sci),
        hirise=hirise > 0,
        n_frames=len(sci),
        nights=tuple(sorted({str(datetime.fromisoformat(f.date_obs) - timedelta(hours=12))[:10]
                             for f in sci if f.date_obs})),
    )
