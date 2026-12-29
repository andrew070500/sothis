"""Optional stage: free retrieval of a planet's atmosphere from its merged spectra, with BeAR.

Needs the merged planet spectra of ``sothis analyse`` and the optional install
(docs/retrieval.md). Everything goes to ``retrieval/<name>/``:

    settings.json     what was run
    checkpoint.hdf5   an interrupted run continues from here
    posterior.csv, summary.json, nights.csv, corner.png, temperature.png, fit.png
    templates/        best-fit model as CCF templates: all species, and each on its own
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
from pathlib import Path

from ..config import Config
from ..runner import StepFailed, require, run

log = logging.getLogger("sothis")

NEEDED = {"sothis_bear": "BeAR", "nautilus": "nautilus-sampler", "corner": "corner", "h5py": "h5py",
          "pybaselines": "pybaselines", "pyarrow": "pyarrow"}


def missing() -> list[str]:
    """What the optional install still lacks (empty: ready)."""
    return [name for module, name in NEEDED.items() if importlib.util.find_spec(module) is None]


def settings_of(cfg: Config) -> dict:
    """Everything the retrieval process needs, as plain values."""
    from .analyse import PLANET_GLOB, Analysis

    r = cfg.retrieve
    analysis = Analysis(cfg)
    name = PLANET_GLOB.replace("*", str(cfg.retrieved_planet()))
    spectrum = require(analysis.merged(name), "Run 'sothis analyse --steps collect preprocess merge' with "
                                              "'analyse: spectra: planets' first.")
    star = r.star_file or cfg.analyse.model_options.get("star_file")
    if star is None:
        log.warning("No star_file (retrieve or analyse.model_options): the spectra are planet / star, but the model is "
                    "not divided by a stellar spectrum. Slow colour differences are filtered out, stellar lines are not.")
    else:
        require(Path(star), "Check 'star_file:'.")
    folder = cfg.project / "retrieval"
    return {
        "planet": analysis.planet_for(name), "spectrum": str(spectrum), "folder": str(folder / str(r.name)),
        "tables": str(folder / "opacity_tables"), "opacities": str(r.opacities) if r.opacities else None,
        "star_file": str(star) if star else None, "species": r.species, "profile": r.profile, "clouds": bool(r.clouds),
        "priors": r.priors, "skip": r.skip, "skip_wavelengths": r.skip_wavelengths,
        "flux_scale": r.flux_scale, "flux_error": r.flux_error, "free_flux": r.free_flux,
        "photometry": r.photometry, "noise_factor": r.noise_factor,
        "epsilon": r.limb_darkening,
        "resolution": r.resolution, "sampling": r.sampling, "levels": r.levels, "live_points": r.live_points,
        "effective_samples": r.effective_samples, "gpu": bool(r.gpu), "seed": r.seed,
        "cores": r.cores or max(1, (os.cpu_count() or 2) // 2),
    }


# these do not change the result, so a run can be continued with other values
FREE_TO_CHANGE = ("cores", "gpu", "effective_samples", "tables", "folder")


def run_stage(cfg: Config, force: bool = False) -> None:
    """Run the retrieval of ``cfg.retrieve``; continues an interrupted one. ``force`` starts over."""
    lacking = missing()
    if lacking:
        raise StepFailed(f"'sothis retrieve' is an optional part and lacks {', '.join(lacking)}: "
                         "pip install ./packaging/bear, then pip install -e \".[retrieve]\" "
                         "(Linux, see docs/retrieval.md)")
    if cfg.retrieve.gpu:
        from ..retrieval.forward import gpu_available

        if not gpu_available():
            raise StepFailed("retrieve.gpu: no NVIDIA GPU with driver 580 or newer found; use 'gpu: false'")
    settings = settings_of(cfg)
    settings["spectrum_time"] = Path(settings["spectrum"]).stat().st_mtime
    folder = Path(settings["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    file, checkpoint, summary = folder / "settings.json", folder / "checkpoint.hdf5", folder / "summary.json"
    if force or not file.exists():
        checkpoint.unlink(missing_ok=True)
    else:
        old = json.loads(file.read_text())
        changed = sorted(k for k in settings if k not in FREE_TO_CHANGE and settings[k] != old.get(k))
        if changed and checkpoint.exists():
            raise StepFailed(f"{folder} holds a run with other settings ({', '.join(changed)}). Give this one another "
                             "'retrieve: name:', or use --force to replace the old run.")
        if not changed and summary.exists():
            log.info("== retrieve: %s is finished (--force to redo)", folder)
            return
    summary.unlink(missing_ok=True)
    file.write_text(json.dumps(settings, indent=1) + "\n")
    log.info("== retrieve: %s, %s", settings["planet"], ", ".join(settings["species"]))
    # one thread per process: many models at the same time are faster than many cores on one model
    threads = str(settings["cores"]) if settings["gpu"] else "1"
    run([sys.executable, "-m", "sothis.retrieval.retrieve", str(file)], cwd=folder,
        logfile=cfg.project / "logs" / "retrieve.log", what=f"retrieve {settings['planet']}",
        env={"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg"})
    log.info("== retrieve: results in %s", folder)
