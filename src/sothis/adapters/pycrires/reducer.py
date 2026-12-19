"""``reduce: reducer: pycrires``: CRIRES+ K/H/J nights with pycrires.

Called by ``PyCriresReducer`` in ``sothis/stages/reduce.py``. Layout of one
observation folder:

    <obs>/raw/        links to the ESO download, named as pycrires expects (ORIGFILE)
    <obs>/extr/       pycrires working folder: raw -> ../raw, calib/, config/,
                      product/, header.csv, files.json, reduction.log,
                      .pycrires_state/ (one marker per finished step)
    <obs>/star.dat                                   stellar spectrum
    <obs>/postavg_planet_spectrum_bgsub_nomodel_<i>.dat       planet i
    <obs>/postavg_planet_spectrum_bgsub_anti_nomodel_<i>.dat  mirrored position

With ``pycrires: extraction: all_rows`` (or ``both``) it also writes
``<obs>/postavg_spectra_all_rows_bgsub_nomodel.dat``: one optimal extraction per
slit row for blind searches / detection maps, in the format
PSF_subtraction_all_rows.py uses (wave, flux, error, wok, rho_px). If
``extraction`` is not set, ``extract: extraction:`` is used (default all_rows).

The planet spectra come out of this reducer directly, so ``sothis extract``
(PSF subtraction for L/M data) has nothing to do for a pycrires night.

Options go in a top-level ``pycrires:`` section of the config (see
``worker.DEFAULTS``); ``python:`` names the interpreter that has pycrires.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from astropy.io import fits

from ...runner import StepFailed, require, run

log = logging.getLogger("sothis")

HERE = Path(__file__).resolve().parent
WORKER = HERE / "worker.py"
WHEREISTHEPLANET = HERE.parents[1] / "extraction" / "whereistheplanet"

# keys of the pycrires: section handled here; everything else goes to the worker
LOCAL_KEYS = {"python", "planets"}


def options(cfg) -> dict:
    """The ``pycrires:`` section of the config (empty dict if absent)."""
    opts = dict((cfg.extra or {}).get("pycrires") or {})
    return opts


def python_for(cfg) -> str:
    """Python interpreter that has pycrires (``pycrires: python:``, default: SOTHIS's own)."""
    py = options(cfg).get("python")
    return str(Path(py).expanduser()) if py else sys.executable


def extraction_for(cfg) -> str:
    """planets | all_rows | both: pycrires.extraction, else extract.extraction (default all_rows)."""
    ext = options(cfg).get("extraction")
    if ext is None:
        ext = cfg.extract.extraction or "all_rows"
    if ext not in ("planets", "all_rows", "both"):
        raise StepFailed(f"pycrires: extraction must be planets, all_rows or both, not '{ext}'")
    return ext


def planets_for(cfg) -> list[str]:
    """whereistheplanet names: pycrires.planets, else extract.modes, else extract.planets (e.g. betapicb)."""
    given = options(cfg).get("planets")
    if given:
        return [str(p) for p in given]
    modes = [m for m in (cfg.extract.modes or []) if m != "all"]
    if not modes:
        if extraction_for(cfg) == "all_rows" and not options(cfg).get("exclude_planet_rows"):
            return []  # the all-rows extraction does not need planet positions
        if cfg.extract.planets:
            return list(cfg.extract.planets)
        raise StepFailed("Give the planets as 'pycrires: planets: [betapicb, ...]' in the config")
    return modes


def tools(cfg) -> dict[str, str | None]:
    """External programs the pycrires reducer needs: esorex and pycrires in its Python (None if missing)."""
    py = python_for(cfg)
    found = {"esorex": shutil.which("esorex"), f"pycrires in {py}": None}
    try:
        out = subprocess.run([py, "-c", "import pycrires; print(pycrires.__file__)"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode == 0:
            found[f"pycrires in {py}"] = out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return found


def _wlen_id(path) -> str | None:
    """INS WLEN ID of a FITS file (None if it has none or cannot be read)."""
    try:
        return fits.getheader(path, 0).get("HIERARCH ESO INS WLEN ID")
    except OSError:
        return None


def stage_raw(source: Path, raw: Path, setting: str | None = None) -> int:
    """Link every FITS file of the ESO download into ``raw``, under its ORIGFILE name.

    pycrires renames ARCFILE names (CRIRE.*.fits) to ORIGFILE names in place;
    linking under the final name means the download is never renamed and a
    re-run does not create a second link for the same frame.

    With ``setting``, frames of another wavelength setting are not linked (and
    links to them from earlier runs are removed): pycrires takes the setting
    of the first frame it finds, so a stray frame of another setting gives a
    wrong telluric model range or trace table.
    """
    raw.mkdir(parents=True, exist_ok=True)
    # Drop links whose target is gone (files moved, renamed or decompressed in
    # the download since the last run); pycrires would crash reading them.
    for link in raw.iterdir():
        if link.is_symlink() and not link.exists():
            link.unlink()
        elif setting and link.is_symlink() and _wlen_id(link) not in (None, setting):
            link.unlink()
    n = 0
    for p in sorted(source.iterdir()):
        if not p.is_file() or not p.name.endswith((".fits", ".fits.Z", ".fits.gz")):
            continue
        if setting and _wlen_id(p) not in (None, setting):
            continue
        name = p.name
        try:
            h = fits.getheader(p, 0)
            if h.get("ARCFILE") == p.name and h.get("ORIGFILE"):
                name = str(h["ORIGFILE"])
        except OSError:
            pass
        dest = raw / name
        if not dest.exists() and not dest.is_symlink():
            os.symlink(p.resolve(), dest)
            n += 1
    return n


def night_date(dirs, info) -> str:
    """Night (YYYY-MM-DD) from the header summary, else from the folder name."""
    s = info.get("summary")
    if s is not None:
        return s.night
    date = dirs.name.split("_")[0]
    if len(date) != 10:
        raise StepFailed(f"Cannot read the night from '{dirs.name}'; name it <YYYY-MM-DD>_<setting>")
    return date


def reduce(cfg, obs, dirs, info, force: str | None = None) -> None:
    """Link the raw frames into ``<obs>/raw`` and run the pycrires worker for one night (resumable; ``force`` names the step to redo from)."""
    if cfg.reduce.clean:
        for d in (dirs.raw, dirs.extr):  # only folders SOTHIS made
            if d.exists():
                log.info("Removing generated folder %s", d)
                shutil.rmtree(d)
    if obs.raw is not None:
        n = stage_raw(require(obs.raw, "Set 'raw:' to the folder downloaded from the ESO archive."),
                      dirs.raw, info.get("setting") or dirs.name.split("_", 1)[-1])
        if n:
            log.info("   linked %d raw files into %s", n, dirs.raw)
    require(dirs.raw, "No raw/ folder: give 'raw:' for this observation in the config.")
    dirs.extr.mkdir(parents=True, exist_ok=True)
    link = dirs.extr / "raw"
    if not link.exists():
        os.symlink(os.path.relpath(dirs.raw, dirs.extr), link)

    opts = {k: v for k, v in options(cfg).items() if k not in LOCAL_KEYS}
    opts["extraction"] = extraction_for(cfg)
    cmd = [
        python_for(cfg), str(WORKER),
        "--workdir", str(dirs.extr),
        "--outdir", str(dirs.root),
        "--date", night_date(dirs, info),
        "--planets", ",".join(planets_for(cfg)),
        "--options", json.dumps(opts),
    ]
    if WHEREISTHEPLANET.is_dir():
        cmd += ["--wip", str(WHEREISTHEPLANET)]
    if force:
        cmd += ["--force", force]
    run(cmd, cwd=dirs.extr, logfile=dirs.reduction_log,
        env={"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}, what="pycrires")
