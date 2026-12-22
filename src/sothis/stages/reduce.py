"""Stage 1: raw frames -> extr/ products, with the reducer chosen in the config.

    reduce:
      reducer: crires_lm     # crires_lm | pycrires | hirise

``crires_lm`` (CRIRES+ L/M bands) calls ``RawDataset(raw).reduce()`` with the
``CRIRESLMAdapter``, the same API as in a notebook. Its reduce_cals.sh is
restartable (markers in ``extr/.reduction_state``), so re-running
``sothis reduce`` resumes where it stopped unless ``reduce.clean`` is set.

``pycrires`` (K/H/J bands) runs pycrires and its own planet extraction in a
separate Python (see :mod:`sothis.adapters.pycrires`). ``hirise`` (HiRISE H band)
runs an unmodified hipipe checkout (see :mod:`sothis.adapters.hirise`). ``auto``
picks one per night from the FITS headers. A new reducer is a subclass of
:class:`Reducer` added to ``REDUCERS``; nothing else in SOTHIS changes.
"""

from __future__ import annotations

import logging
import os
import shutil
import shlex
import sys
from pathlib import Path

from ..config import ConfigError, Config, Observation
from ..headers import scan_raw, summarise_science
from ..layout import ObservationDirs, ProjectLayout
from ..runner import StepFailed, require, run

log = logging.getLogger("sothis")

WORKFLOW = Path(__file__).resolve().parents[1] / "adapters" / "crires_lm" / "workflow"


def resolve(obs: Observation, layout: ProjectLayout) -> tuple[ObservationDirs, dict]:
    """Work out folder name, setting and exposure time, from headers if not given."""
    info: dict = {"setting": obs.setting, "exposure_time": obs.exposure_time}
    name = obs.name
    if obs.raw is not None and (name is None or obs.setting is None or obs.exposure_time is None):
        require(obs.raw, "Set 'raw:' to the folder downloaded from the ESO archive.")
        try:
            frames = scan_raw(obs.raw)
        except ValueError as exc:
            raise StepFailed(str(exc)) from None
        summary = summarise_science(frames, obs.setting)
        if name is None and summary.hirise and len(summary.nights) > 1:
            raise StepFailed(
                f"{obs.raw} holds HiRISE frames of several nights ({', '.join(summary.nights)}), e.g. backgrounds "
                "taken on other nights. Set 'name: <date>_<setting>' for this observation.")
        name = name or summary.name
        info["setting"] = info["setting"] or summary.setting
        if info["exposure_time"] is None and summary.dit is not None:
            info["exposure_time"] = summary.dit
        info["summary"] = summary
    if name is None:
        raise StepFailed("Observation has neither 'name' nor readable raw frames")
    return layout.observation(name), info


def _reduction_env(cfg: Config, dirs: ObservationDirs) -> dict[str, str]:
    """Environment for the CRIRES_LM reduction (applied to os.environ while it runs).

    - MOLECFIT_BACKEND and MF_WLC_MAX come from the config, so nobody has to
      export them by hand.
    - MOLECFIT_RECIPE_DIR only if the config names one; otherwise the adapter's
      environment check finds the Homebrew molecfit recipes itself and sets
      PYESOREX_PLUGIN_DIR.
    - reduce_cals.sh calls bare ``python`` for its helper tools and the
      CRIRES_LM Python recipes; a ``python`` wrapper that runs SOTHIS's own
      interpreter goes first on PATH. It is a small script, not a symlink:
      a symlink to a venv's python outside the venv loses the venv
      (``pyvenv.cfg`` is looked up next to the link), so ``sothis`` would not
      be importable.
    """
    bindir = dirs.root / ".sothis-bin"
    bindir.mkdir(parents=True, exist_ok=True)
    wrapper = bindir / "python"
    if wrapper.is_symlink() or wrapper.exists():
        wrapper.unlink()
    wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    wrapper.chmod(0o755)
    env = {
        "MOLECFIT_BACKEND": cfg.reduce.molecfit_backend,
        "MF_WLC_MAX": str(cfg.reduce.mf_wlc_max),
        "MF_GDAS_PROFILE": str(getattr(cfg.reduce, "gdas_profile", "auto")),
        "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    if cfg.reduce.molecfit_plugins:
        env["MOLECFIT_RECIPE_DIR"] = str(Path(cfg.reduce.molecfit_plugins).expanduser())
    return env


class _patched_environ:
    """Context manager that sets environment variables and restores the old values on exit."""
    def __init__(self, env: dict[str, str]):
        self.env, self.saved = env, {}

    def __enter__(self):
        for k, v in self.env.items():
            self.saved[k] = os.environ.get(k)
            os.environ[k] = v

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Reducer:
    """One reduction backend. Subclasses implement :meth:`reduce`.

    ``makes_spectra``: the reducer writes the planet/anti spectra and star.dat
    into <obs>/ itself, so the extract stage is skipped for it.
    """

    name = "reducer"
    bands = ""
    makes_spectra = False

    def __init__(self, cfg: Config):
        """Keep the config."""
        self.cfg = cfg

    def tools(self) -> dict[str, str | None]:
        """External programs this reducer needs, name -> path (None if missing)."""
        return {}

    def reduce(self, obs: Observation, dirs: ObservationDirs, info: dict) -> None:
        """Reduce one observation into ``dirs`` (``info`` from :func:`resolve`). The base class raises 'not implemented'."""
        raise StepFailed(
            f"Reducer '{self.name}' ({self.bands}) is not implemented yet. "
            f"Available now: {', '.join(n for n, k in REDUCERS.items() if k.ready)}."
        )

    ready = False


class PyCriresReducer(Reducer):
    """pycrires reduction + PSF-weighted extraction.

    The work is done in ``sothis.adapters.pycrires``; its worker runs in the
    separate Python given by the top-level ``pycrires: python:`` config entry.
    """

    name = "pycrires"
    bands = "CRIRES+ K/H/J"
    ready = True
    makes_spectra = True

    @staticmethod
    def _impl():
        """Import the pycrires adapter module (fails clearly if it is missing)."""
        try:
            from ..adapters.pycrires import reducer as impl
        except ImportError as exc:
            raise StepFailed(f"pycrires adapter not installed with SOTHIS ({exc})") from exc
        return impl

    def tools(self):
        """External programs the pycrires reducer needs (its Python, esorex)."""
        return self._impl().tools(self.cfg)

    def reduce(self, obs: Observation, dirs: ObservationDirs, info: dict) -> None:
        """Reduce and extract one observation with pycrires."""
        self._impl().reduce(self.cfg, obs, dirs, info)


class HiRISEReducer(Reducer):
    """HiRISE H-band reduction with an unmodified hipipe (``hirise:`` config section)."""

    name = "hirise"
    bands = "HiRISE H band"
    ready = True
    makes_spectra = True

    def tools(self):
        """hipipe, importable in its Python."""
        from ..adapters.hirise import reducer as impl
        return impl.tools(self.cfg)

    def reduce(self, obs: Observation, dirs: ObservationDirs, info: dict) -> None:
        """Reduce one night with hipipe and write its spectra."""
        from ..adapters.hirise import reducer as impl
        impl.reduce(self.cfg, obs, dirs, info)


class CriresLMReducer(Reducer):
    """CRIRES+ L/M reduction with the CRIRES_LM workflow (esorex, cr2res, molecfit)."""
    name = "crires_lm"
    bands = "CRIRES+ L/M"
    ready = True

    def tools(self):
        """Paths of esorex (and pyesorex, only if SOTHIS_USE_PYESOREX asks for it); None if missing."""
        names = ["esorex"]
        if os.environ.get("SOTHIS_USE_PYESOREX", "").lower() in ("1", "true", "yes"):
            names.append("pyesorex")
        return {t: shutil.which(t) for t in names}

    def reduce(self, obs: Observation, dirs: ObservationDirs, info: dict) -> None:
        """Reduce one observation (see :func:`_crires_lm`)."""
        cfg = self.cfg
        _crires_lm(cfg, obs, dirs, info)



class AutoReducer(Reducer):
    """``reduce: reducer: auto``: each night gets hirise (HiRISE frames), crires_lm (L/M) or pycrires (K/H/J/Y)."""

    name = "auto"
    bands = "chosen per night from the headers"
    ready = True

    def tools(self):
        """Tools of every reducer the configured nights need."""
        tools = {}
        layout = ProjectLayout(self.cfg.project)
        for obs in self.cfg.observations:
            if obs.skip:
                continue
            try:
                tools.update(reducer_for(self.cfg, obs, layout=layout).tools())
            except (StepFailed, ValueError, OSError):
                continue
        return tools


REDUCERS: dict[str, type[Reducer]] = {
    k.name: k for k in (CriresLMReducer, PyCriresReducer, HiRISEReducer)
}


def get_reducer(cfg: Config, name: str | None = None) -> Reducer:
    """Return the reducer called ``name`` (default ``reduce.reducer``; ``auto`` is checked
    but needs a night, see :func:`reducer_for`). Raises StepFailed for an unknown name."""
    name = name or cfg.reduce.reducer
    if name == "auto":
        return AutoReducer(cfg)
    try:
        return REDUCERS[name](cfg)
    except KeyError:
        raise StepFailed(
            f"Unknown reducer '{name}'. Choose auto or one of: {', '.join(REDUCERS)}"
        ) from None


def _is_hirise(obs: Observation, setting: str | None, info: dict | None, dirs: ObservationDirs | None) -> bool:
    """True for a HiRISE night: from its frames, or for a night without raw from SOTHIS's own HiRISE folder."""
    if not str(setting or "").upper().startswith("H"):
        return False  # HiRISE observes in the H band only
    summary = (info or {}).get("summary")
    if summary is None and obs.raw is not None:
        try:
            summary = summarise_science(scan_raw(obs.raw), setting)
        except (ValueError, OSError):
            summary = None
    if summary is not None:
        return summary.hirise
    return dirs is not None and (dirs.extr / "hirise").is_dir()


def reducer_for(cfg: Config, obs: Observation, info: dict | None = None,
                layout: ProjectLayout | None = None) -> Reducer:
    """The reducer for one night: its ``reducer:``, else ``reduce.reducer``, with ``auto``
    chosen from the night's headers (HiRISE -> hirise, else by setting: L/M -> crires_lm,
    K/H/J/Y -> pycrires)."""
    setting = (info or {}).get("setting")
    if not setting:
        dirs, info = resolve(obs, layout or ProjectLayout(cfg.project))
        # nights given by folder name only: <date>_<setting>
        setting = info.get("setting") or (dirs.name.rsplit("_", 1)[-1] if "_" in dirs.name else None)
    dirs = (layout or ProjectLayout(cfg.project)).observation(obs.name) if obs.name else None
    try:
        return get_reducer(cfg, cfg.reducer_for(setting, obs, _is_hirise(obs, setting, info, dirs)))
    except ConfigError as exc:
        raise StepFailed(str(exc)) from None


def reduction_complete(dirs: ObservationDirs) -> bool:
    """True if every stage of the night's reduce_cals.sh has its marker in extr/.reduction_state."""
    script = dirs.extr / "reduce_cals.sh"
    state = dirs.extr / ".reduction_state"
    if not script.exists() or not state.is_dir():
        return False
    total = sum(1 for line in script.read_text().splitlines() if line.startswith("    finish_stage "))
    return total > 0 and len(list(state.glob("*.done"))) >= total


def reduce_observation(cfg: Config, obs: Observation, layout: ProjectLayout) -> ObservationDirs:
    """Reduce one observation with the configured reducer and return its folders."""
    dirs, info = resolve(obs, layout)
    reducer = reducer_for(cfg, obs, info)
    if reducer.name == "crires_lm" and not cfg.reduce.clean and reduction_complete(dirs):
        log.info("== reduce %s: all stages already done, skipping (use --clean to redo)", dirs.name)
        return dirs
    log.info("== reduce %s with %s (setting %s)", dirs.name, reducer.name, info["setting"])
    if "summary" in info:
        s = info["summary"]
        if s.hirise:
            log.info("   target %s, %d HiRISE frames (objects and backgrounds)", s.target, s.n_frames)
        else:
            log.info("   target %s, %d A + %d B science frames, DIT %s s", s.target, s.n_a, s.n_b, s.dit)
        if s.n_a != s.n_b and not s.hirise:
            log.warning("   unequal A/B nod counts; the workflow drops the unmatched nod")

    reducer.reduce(obs, dirs, info)
    return dirs


def _keep_one_exposure_time(raw, wanted, folder) -> None:
    """Keep only science frames of one exposure time: ``wanted`` (config or headers)
    if it occurs, else the most common one. The CRIRES_LM workflow reduces one
    exposure time per night."""
    from collections import Counter
    science = [f for f in raw.files if f.is_science and f.exp_time is not None]
    counts = Counter(float(f.exp_time) for f in science)
    keep = None
    if wanted is not None:
        keep = next((t for t in counts if abs(t - float(wanted)) < 1e-6), None)
    if keep is None:
        keep = counts.most_common(1)[0][0]
    dropped = [f for f in science if abs(float(f.exp_time) - keep) > 1e-6]
    raw.files = [f for f in raw.files if f not in dropped]
    others = ", ".join(f"{t:g} s" for t in sorted(counts) if t != keep)
    log.warning("   %s holds science frames with several exposure times; using %g s, "
                "ignoring %d frame(s) with %s", folder, keep, len(dropped), others)


def _crires_lm(cfg: Config, obs: Observation, dirs: ObservationDirs, info: dict) -> None:
    """Reduce with the RawDataset/adapter API: RawDataset -> CRIRESLMAdapter.reduce().

    The adapter validates, fixes (odd nods, unmatched darks), copies the frames
    listed in the ESO XML files into <obs>/raw, writes extr/reduce_cals.sh and
    runs it. The script skips stages already done (extr/.reduction_state).
    """
    if " " in str(dirs.root):
        raise StepFailed(
            f"{dirs.root} contains a space. esorex SOF files and molecfit's GDAS "
            "extraction break on spaces (molecfit silently falls back to an average "
            "atmosphere). Move 'project:' to a path without spaces."
        )
    if obs.raw is None:
        raise StepFailed(f"{dirs.name}: give 'raw:' (the ESO download) to reduce it")
    require(obs.raw, "Set 'raw:' to the folder downloaded from the ESO archive.")
    from ..adapters.crires_lm import CRIRESLMAdapter
    from ..datasets import RawDataset

    raw = RawDataset(obs.raw)
    setting = dirs.name.split("_", 1)[-1]
    raw_setting = getattr(raw, "setting", setting)
    if isinstance(raw_setting, set) and setting in raw_setting:
        others = sorted(raw_setting - {setting})
        dropped = [f for f in raw.files if f.is_science and f.wave_setting != setting]
        raw.files = [f for f in raw.files if f not in dropped]
        log.warning("   %s holds science frames of several settings; using %s, "
                    "ignoring %d frame(s) of %s", obs.raw, setting, len(dropped), ", ".join(others))
    exp_times = getattr(raw, "exp_time", None)
    if isinstance(exp_times, set):
        _keep_one_exposure_time(raw, info.get("exposure_time"), obs.raw)
    name = raw.name
    if not isinstance(name, str) or name != dirs.name:
        raise StepFailed(
            f"RawDataset names this night {name!r} but the config/headers give {dirs.name!r}. "
            "Remove 'name:' for this observation, or check that the folder holds one night "
            "and one setting."
        )
    if cfg.reduce.clean and dirs.extr.exists():
        log.info("Removing generated folder %s", dirs.extr)
        shutil.rmtree(dirs.extr)

    adapter = CRIRESLMAdapter(data_dir=dirs.root.parent)
    raw.set_adapter(adapter)
    with _patched_environ(_reduction_env(cfg, dirs)):
        try:
            raw.reduce()
        except SystemExit as exc:  # the adapter calls quit() on a failed script
            raise StepFailed(
                f"CRIRES_LM reduction of {dirs.name} failed (status {exc.code}). "
                f"Log: {dirs.root / 'reduction.log'}. Re-run 'sothis reduce' to resume."
            ) from None
        except RuntimeError as exc:
            raise StepFailed(f"{dirs.name}: {exc}") from None


def run_stage(cfg: Config, only: list[str] | None = None) -> None:
    """Reduce every observation (or those in ``only``) that is not marked ``skip``."""
    get_reducer(cfg)  # fail before touching any folder if the name is wrong
    layout = ProjectLayout(cfg.project)
    layout.create()
    for obs in cfg.observations:
        if obs.skip:
            continue
        dirs, _ = resolve(obs, layout)
        if only and dirs.name not in only:
            continue
        reduce_observation(cfg, obs, layout)
