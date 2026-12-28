"""Stage 2: extr/ products -> planet and anti-planet spectra (PSF subtraction).

Runs ``sothis/extraction/PSF_subtraction_all_rows.py`` once per extraction
mode (planets and/or all rows) inside each observation's ``extr`` folder.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from ..config import Config
from ..layout import ObservationDirs, ProjectLayout
from ..runner import StepFailed, require, run
from .reduce import get_reducer, reducer_for, resolve

log = logging.getLogger("sothis")

FLAT = "cr2res_util_normflat_Open_master_flat.fits"  # as in PSF_subtraction_all_rows.py
EXTRACTION = Path(__file__).resolve().parents[1] / "extraction"


def _flag(value: bool) -> str:
    """Boolean for the PSF script's ``type=bool`` arguments: 'True', or '' for False."""
    # The PSF script parses booleans with argparse type=bool, where any
    # non-empty string is True. An empty string is the only way to pass False.
    return "True" if value else ""


def _jobs(ex) -> list[tuple[str, list[str]]]:
    """(label, -em arguments) for each run of the PSF-subtraction script."""
    jobs = []
    if ex.extraction in ("planets", "both"):
        jobs.append(("planets", list(ex.planets)))
    if ex.extraction in ("all_rows", "both"):
        jobs.append(("all_rows", ["all"]))
    return jobs


def extract_observation(cfg: Config, dirs: ObservationDirs, force: bool = False) -> None:
    """Run the PSF subtraction for one observation (each mode in ``extract.extraction``); skips modes whose output exists unless ``force``."""
    ex = cfg.extract
    script = require(EXTRACTION / f"{ex.script}.py", "Unknown 'extract: script:' name.")
    require(dirs.extr / "cr2res_obs_nodding_trace_wave_A.fits",
            f"Run 'sothis reduce' for {dirs.name} first.")
    frames = dirs.frame_differences()
    if not frames:
        raise StepFailed(
            f"{dirs.name}: no cr2res_util_calib_science_AmB_indiv_*.fits in {dirs.extr}. "
            "The reduction's last stages (individual frames, A-B subtraction) have not run."
        )
    if ex.apply_flat:
        require(dirs.extr / FLAT, "'extract: apply_flat:' needs the normalised flat made by 'sothis reduce'.")
    obs_num = 2 * len(frames)  # AmB + BmA frames
    for label, em in _jobs(ex):
        # A marker exists while the script runs and is removed when it succeeds, so
        # outputs left by a crashed run (e.g. planet 0 written, planet 1 not) are
        # not mistaken for a finished extraction.
        running = dirs.root / f".extract_{label}.running"
        done = dirs.all_rows.exists() if label == "all_rows" else bool(dirs.spectra())
        if done and running.exists():
            log.info("== extract %s (%s): previous run did not finish; extracting again", dirs.name, label)
            done = False
        if done and not force:
            log.info("== extract %s (%s): output already there, skipping (use --force)",
                     dirs.name, label)
            continue
        running.touch()
        log.info("== extract %s (%s): %d A-B pairs, obs_num=%d, -em %s",
                 dirs.name, label, len(frames), obs_num, " ".join(em))
        run(
            [
                sys.executable, str(script),
                "-f", f"{dirs.extr}/",  # trailing slash: the script reads date/setting from the path
                "-ntf", _flag(ex.normalised_total_flux),
                "-k", _flag(ex.uniform_knots),
                "-s", _flag(ex.check_plots),
                "-obs_num", str(obs_num),
                *(["--flat"] if ex.apply_flat else []),
                "-em", *em,
            ],
            cwd=dirs.extr,
            logfile=dirs.root / "extract.log",
            what=f"{ex.script} ({label})",
        )
        running.unlink(missing_ok=True)


def run_stage(cfg: Config, only: list[str] | None = None, force: bool = False) -> None:
    """Run the extraction for every observation (or those in ``only``). Skipped when the reducer already writes spectra (pycrires)."""
    get_reducer(cfg)  # unknown reducer name: fail early
    layout = ProjectLayout(cfg.project)
    for obs in cfg.observations:
        if obs.skip:
            continue
        dirs, info = resolve(obs, layout)
        if only and dirs.name not in only:
            continue
        reducer = reducer_for(cfg, obs, info)
        if reducer.makes_spectra:
            log.info("== extract %s: skipped, the %s reducer already wrote the spectra", dirs.name, reducer.name)
            continue
        extract_observation(cfg, dirs, force=force)
