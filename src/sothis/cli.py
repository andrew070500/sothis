"""The ``sothis`` command.

    sothis init   betapic.yaml          write a commented config to fill in
    sothis check  betapic.yaml          config, inputs and external tools, nothing run
    sothis status betapic.yaml          what is done for each observation
    sothis reduce betapic.yaml          raw frames -> extr/            (CRIRES_LM workflow)
    sothis extract betapic.yaml         extr/ -> planet spectra        (PSF subtraction)
    sothis analyse betapic.yaml         spectra -> CCF (planets) or CCF maps (all rows)
    sothis run    betapic.yaml          all three, skipping what is already done
    sothis retrieve betapic.yaml        merged planet spectra -> free retrieval (BeAR, optional install)

reduce, extract and run take --jobs N to process N nights at the same time.
With several nights the console shows one line per finished step (full output
in the per-night logs); -v shows everything, -q forces the short form.
"""

from __future__ import annotations

import argparse
import logging
import importlib.util
import shutil
import sys
from datetime import datetime
from pathlib import Path

from ._meta import TOOL_NAME, __version__
from .config import Config, ConfigError
from .layout import ProjectLayout
from .runner import StepFailed, log, setup_logging

EXAMPLE = Path(__file__).resolve().parent / "data" / "example_config.yaml"
ALL_SETTINGS = EXAMPLE.with_name("all_settings.yaml")


def _load(args, logfile: bool = True) -> Config:
    """Load the config named on the command line and set up logging (to ``<project>/logs/<command>-<time>.log`` if ``logfile``)."""
    cfg = Config.load(args.config)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = ProjectLayout(cfg.project).logs / f"{args.command}-{stamp}.log" if logfile else None
    setup_logging(path, args.verbose)
    return cfg


def cmd_init(args) -> int:
    """``sothis init``: copy the example config (``--all``: the one with every setting) to the given path (never overwrites). Returns the exit code."""
    dest = Path(args.config)
    if dest.exists():
        print(f"{dest} already exists; not overwriting it.")
        return 1
    shutil.copy(ALL_SETTINGS if args.all else EXAMPLE, dest)
    print(f"Wrote {dest}. Fill in 'project' and 'observations', then run: {TOOL_NAME} check {dest}")
    return 0


def _module(name: str) -> str:
    """Return 'ok' if the Python module ``name`` is importable, else 'MISSING'."""
    return "ok" if importlib.util.find_spec(name) else "MISSING"


def cmd_check(args) -> int:
    """``sothis check``: validate the config, each observation's raw data, the reducer's external tools and the optional libraries. Runs nothing; exit code 1 if anything is missing."""
    from .stages.reduce import resolve

    cfg = _load(args, logfile=False)
    layout = ProjectLayout(cfg.project)
    print(f"Target {cfg.target} ({cfg.systemic_velocity:g} km/s), planets {cfg.planets}, project {cfg.project}")
    problems = 0
    if " " in str(cfg.project):
        problems += 1
        print("  project path contains a space; esorex SOF files break on that. Pick a path without spaces.")
    for obs in cfg.observations:
        try:
            dirs, info = resolve(obs, layout)
            s = info.get("summary")
            extra = "" if not s else f", {s.n_frames} HiRISE frames" if s.hirise else \
                f", {s.n_a} A + {s.n_b} B frames, DIT {s.dit}"
            try:
                from .stages.reduce import reducer_for

                rname = reducer_for(cfg, obs, info, layout).name
            except StepFailed as exc:
                rname, problems = f"? ({exc})", problems + 1
            print(f"  {dirs.name}: setting {info['setting']}, exposure {info['exposure_time']}{extra}, reducer {rname}")
        except (StepFailed, ValueError, OSError) as exc:
            problems += 1
            print(f"  observation {obs.raw or obs.name}: {exc}")
    from .stages.reduce import get_reducer

    try:
        reducer = get_reducer(cfg)
        tools = reducer.tools()
        status = "ready" if reducer.ready else "NOT IMPLEMENTED YET"
        print(f"Reducer {reducer.name} ({reducer.bands}): {status}")
        for t, path in tools.items():
            print(f"  {t}: {path or 'MISSING'}")
        problems += (not reducer.ready) + sum(p is None for p in tools.values())
    except StepFailed as exc:
        problems += 1
        print(exc)
    print("Extraction libs:  ", ", ".join(f"{m} {_module(m)}" for m in ("lmfit", "orbitize", "h5py")))
    print("Analysis libs:    ", ", ".join(
        f"{m} {_module(m)}" for m in ("petitRADTRANS", "pybaselines", "pyperclip", "PyAstronomy", "pyarrow")))
    from .stages.retrieve import missing

    lacking = missing()
    print("Retrieval:        ", "ready" if not lacking else
          f"not installed ({', '.join(lacking)} missing); optional, only for '{TOOL_NAME} retrieve'")
    print("Analysis:         ", " + ".join(cfg.analysis_modes()), "spectra;",
          f"{len(cfg.analyse.models)} model(s);",
          "telluric cut on" if cfg.analyse.cut_tellurics else "telluric cut off")
    for note in cfg.analyse.notes:
        print("  config note:", note)
    return 1 if problems else 0


def cmd_status(args) -> int:
    """``sothis status``: print, per observation, finished reduction stages, A-B frames, extracted spectra and whether the all-rows file exists."""
    from .stages.reduce import resolve

    cfg = _load(args, logfile=False)
    layout = ProjectLayout(cfg.project)
    print(f"{'observation':24} {'stages':>9} {'A-B':>5} {'spectra':>8} {'all-rows':>9}")
    for obs in cfg.observations:
        try:
            dirs, _ = resolve(obs, layout)
        except (StepFailed, ValueError, OSError) as exc:
            print(f"{str(obs.raw or obs.name):24} {exc}")
            continue
        state = dirs.extr / ".reduction_state"
        done = len(list(state.glob("*.done"))) if state.is_dir() else 0  # one marker per finished stage
        script = dirs.extr / "reduce_cals.sh"
        total = sum(1 for ln in script.read_text().splitlines() if ln.startswith("    finish_stage ")) \
            if script.exists() else 0
        for pstate in (dirs.extr / ".pycrires_state", dirs.extr / ".hirise_state"):
            if pstate.is_dir():  # pycrires, HiRISE nights: worker steps instead of reduce_cals.sh stages
                done = len(list(pstate.glob("*.done")))
                total = int((pstate / "total").read_text()) if (pstate / "total").exists() else 0
        stages = f"{done}/{total}" if total else str(done)
        rows = "yes" if dirs.all_rows.exists() else "-"
        print(f"{dirs.name:24} {stages:>9} {len(dirs.frame_differences()):>5} {len(dirs.spectra()):>8} {rows:>9}")
    return 0


def _summary_mode(cfg: Config, args) -> bool:
    """True if nights run as child processes with one console line per finished step.

    That is the case with ``--jobs`` > 1, with ``--quiet``, and by default when
    more than one night is processed (``--verbose`` keeps the full output).
    """
    if args.jobs > 1 or args.quiet:
        return True
    if args.verbose:
        return False
    from .parallel import night_names

    return len(night_names(cfg, args.only)) > 1


def cmd_reduce(args) -> int:
    """``sothis reduce``: run the reduction stage (``--only`` observations, ``--clean`` to start over)."""
    from .stages import reduce

    cfg = _load(args)
    if _summary_mode(cfg, args):
        from .parallel import run_parallel

        run_parallel(cfg, ["reduce"], args.jobs, only=args.only,
                     extra={"reduce": ["--clean"] if args.clean else []}, verbose=args.verbose)
        return 0
    if args.clean:
        cfg.reduce.clean = True
    reduce.run_stage(cfg, only=args.only)
    return 0


def cmd_extract(args) -> int:
    """``sothis extract``: run the PSF-subtraction stage (``--only``, ``--force``)."""
    from .stages import extract

    cfg = _load(args)
    if _summary_mode(cfg, args):
        from .parallel import run_parallel

        run_parallel(cfg, ["extract"], args.jobs, only=args.only,
                     extra={"extract": ["--force"] if args.force else []}, verbose=args.verbose)
        return 0
    extract.run_stage(cfg, only=args.only, force=args.force)
    return 0


def cmd_analyse(args) -> int:
    """``sothis analyse``: run the analysis stage (``--steps`` subset, ``--planet``, ``--force``)."""
    from .stages import analyse

    cfg = _load(args)
    cfg.analyse.planet = args.planet or cfg.analyse.planet
    analyse.run_stage(cfg, steps=args.steps, force=args.force)
    return 0


def cmd_retrieve(args) -> int:
    """``sothis retrieve``: free retrieval with BeAR (optional install; ``--planet``, ``--force`` starts over)."""
    from .stages import retrieve

    cfg = _load(args)
    cfg.retrieve.planet = args.planet or cfg.retrieve.planet
    retrieve.run_stage(cfg, force=args.force)
    return 0


def cmd_run(args) -> int:
    """``sothis run``: reduce, extract and analyse in turn, skipping work that is already done."""
    from .stages import analyse, extract, reduce

    cfg = _load(args)
    if _summary_mode(cfg, args):
        from .parallel import run_parallel

        run_parallel(cfg, ["reduce", "extract"], args.jobs, only=args.only, verbose=args.verbose)
    else:
        reduce.run_stage(cfg, only=args.only)
        extract.run_stage(cfg, only=args.only)
    analyse.run_stage(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser with one sub-command per stage."""
    p = argparse.ArgumentParser(prog=TOOL_NAME, description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"{TOOL_NAME} {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help_):
        """Add sub-command ``name`` (with the config argument and ``-v``) bound to ``func``."""
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("config", help="target config file (YAML)")
        sp.add_argument("-v", "--verbose", action="store_true")
        sp.set_defaults(func=func)
        return sp

    sp = add("init", cmd_init, "write an example config")
    sp.add_argument("--all", action="store_true", help="with every possible setting, its default and what it does")
    add("check", cmd_check, "check config, inputs and tools without running anything")
    add("status", cmd_status, "show progress per observation")
    sp = add("reduce", cmd_reduce, "reduce raw frames with the reducer set in the config")
    sp.add_argument("--only", nargs="+", metavar="OBS", help="only these observation folders")
    sp.add_argument("--clean", action="store_true",
                    help="delete SOTHIS-made raw/ and extr/ first (the source data is never touched)")
    sp.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                    help="nights processed at the same time (default 1); cores are shared between them")
    sp.add_argument("-q", "--quiet", action="store_true",
                    help="one line per finished step (default when several nights run); -v shows everything")
    sp = add("extract", cmd_extract, "PSF subtraction and planet spectrum extraction")
    sp.add_argument("--only", nargs="+", metavar="OBS")
    sp.add_argument("--force", action="store_true", help="redo even if spectra exist")
    sp.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                    help="nights processed at the same time (default 1); cores are shared between them")
    sp.add_argument("-q", "--quiet", action="store_true",
                    help="one line per finished step (default when several nights run); -v shows everything")
    sp = add("analyse", cmd_analyse, "preprocess, merge and cross-correlate")
    sp.add_argument("--steps", nargs="+", metavar="STEP",
                    help="collect tellurics preprocess merge model ccf plot")
    sp.add_argument("--planet", metavar="PLANET", help="analyse only this planet, e.g. b (instead of 'analyse: planet:')")
    sp.add_argument("--force", action="store_true")
    sp = add("retrieve", cmd_retrieve, "free retrieval of a planet's atmosphere (BeAR, optional install)")
    sp.add_argument("--planet", metavar="PLANET", help="retrieve this planet, e.g. b (instead of 'retrieve: planet:')")
    sp.add_argument("--force", action="store_true", help="start over instead of continuing or keeping an earlier run")
    sp = add("run", cmd_run, "reduce, extract and analyse, skipping finished work")
    sp.add_argument("--only", nargs="+", metavar="OBS")
    sp.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                    help="nights processed at the same time (default 1); cores are shared between them")
    sp.add_argument("-q", "--quiet", action="store_true",
                    help="one line per finished step (default when several nights run); -v shows everything")
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``sothis`` command. Returns 0 on success, 2 on a config or step error, 130 on Ctrl-C."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, StepFailed) as exc:
        if logging.getLogger().handlers:
            log.error("%s", exc)
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
