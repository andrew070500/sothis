"""Run the per-night stages (reduce, extract) for several nights at once.

``sothis reduce|extract|run <config> --jobs N`` hands each night to a worker.
A worker runs ``sothis <stage> <config> --only <night>`` in a child process
(for ``run``: reduce, then extract, for the same night), with its output in
``<project>/logs/<night>-<stage>-<time>.log`` and no terminal input, so the
nights cannot interfere with each other. The PSF subtraction is multi-core
itself; each worker gets ``SOTHIS_PROCESSES = cores // N`` so N nights share
the machine instead of each asking for all of it. A night that fails does not
stop the others; a summary at the end lists the failures and their logs.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from .config import Config
from .layout import ProjectLayout
from .runner import StepFailed, log

_ENTRY = "import sys; from sothis.cli import main; sys.exit(main())"


def night_names(cfg: Config, only: list[str] | None = None) -> list[str]:
    """Folder names of the observations to process (not ``skip``, and in ``only`` if given)."""
    from .stages.reduce import resolve

    layout = ProjectLayout(cfg.project)
    names = []
    for obs in cfg.observations:
        if obs.skip:
            continue
        name = resolve(obs, layout)[0].name
        if (not only or name in only) and name not in names:
            names.append(name)
    return names


def processes_per_job(jobs: int) -> int:
    """Cores for each of ``jobs`` workers: ``SOTHIS_PROCESSES`` (or all cores) divided by ``jobs``, at least 1."""
    total = int(os.environ.get("SOTHIS_PROCESSES", 0)) or os.cpu_count() or 1
    return max(1, total // max(1, jobs))


def _run_night(cfg: Config, name: str, stages: list[str], extra: dict[str, list[str]], env: dict[str, str],
               logs: Path, stamp: str) -> tuple[str, str | None, Path | None, float]:
    """Run ``stages`` for one night in child processes. Returns (night, failed stage or None, its log, seconds)."""
    start = time.monotonic()
    for stage in stages:
        logfile = logs / f"{name}-{stage}-{stamp}.log"
        cmd = [sys.executable, "-c", _ENTRY, stage, str(cfg.path), "--only", name, *extra.get(stage, [])]
        with logfile.open("w") as fh:
            result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        if result.returncode != 0:
            return name, stage, logfile, time.monotonic() - start
    return name, None, None, time.monotonic() - start


def run_parallel(cfg: Config, stages: list[str], jobs: int, only: list[str] | None = None,
                 extra: dict[str, list[str]] | None = None) -> None:
    """Run ``stages`` (``reduce`` and/or ``extract``, in that order) for every night, ``jobs`` nights at a time.

    ``extra`` maps a stage to additional command-line arguments (e.g. ``{"extract": ["--force"]}``).
    Raises :class:`StepFailed` after all nights finished if any of them failed.
    """
    names = night_names(cfg, only)
    if not names:
        log.info("no observations to process")
        return
    jobs = max(1, min(jobs, len(names)))
    per_job = processes_per_job(jobs)
    env = {**os.environ, "SOTHIS_PROCESSES": str(per_job)}
    logs = ProjectLayout(cfg.project).logs
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log.info("== %s for %d night(s), %d at a time, %d process(es) each; logs in %s",
             " + ".join(stages), len(names), jobs, per_job, logs)

    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_run_night, cfg, n, stages, extra or {}, env, logs, stamp) for n in names]
        for done, fut in enumerate(as_completed(futures), 1):
            name, stage, logfile, seconds = fut.result()
            if stage is None:
                log.info("   [%d/%d] %s done (%.0f min)", done, len(names), name, seconds / 60)
            else:
                failed.append((name, stage, logfile))
                log.error("   [%d/%d] %s FAILED in %s (%.0f min); log: %s",
                          done, len(names), name, stage, seconds / 60, logfile)
    if failed:
        lines = "\n".join(f"  {n}: {s} failed, see {f}" for n, s, f in failed)
        raise StepFailed(f"{len(failed)} of {len(names)} night(s) failed:\n{lines}")
    log.info("== all %d night(s) finished", len(names))
