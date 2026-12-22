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
import re
import shlex
import subprocess
import sys
import threading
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
        try:
            name = resolve(obs, layout)[0].name
        except (StepFailed, OSError) as exc:
            log.error("observation %s left out: %s", obs.raw or obs.name, exc)
            continue
        if (not only or name in only) and name not in names:
            names.append(name)
    return names


def processes_per_job(jobs: int) -> int:
    """Cores for each of ``jobs`` workers: ``SOTHIS_PROCESSES`` (or all cores) divided by ``jobs``, at least 1."""
    total = int(os.environ.get("SOTHIS_PROCESSES", 0)) or os.cpu_count() or 1
    return max(1, total // max(1, jobs))


def _kind(description: str) -> str:
    """Stage kind: the description without numbers ('Reduce individual A frame 0012' -> 'Reduce individual A frame')."""
    return re.sub(r"[\d=,]+", "", description).strip()


class Progress:
    """Turns one night's output into short milestone lines with a rough time estimate.

    Milestones: reduction stages (``Completed stage: ...`` from reduce_cals.sh,
    out of the number of stages in that script) and extracted frames
    (``[FRAME DONE] n`` from the PSF subtraction, out of ``[FRAMES] N``). The
    estimate assumes the remaining stages/frames take as long on average as
    the finished ones, so it is rough for the reduction (molecfit stages are
    the slow ones).
    """

    def __init__(self, name: str, extr: Path):
        self.name = name
        self.extr = extr
        self.start("")

    def start(self, stage: str) -> None:
        """Reset the counters for a new sothis stage (reduce, extract)."""
        self.stage = stage
        self.total = 0  # stages or frames in this run
        self.done = 0  # finished (including stages skipped because done earlier)
        self.ran = 0  # finished in this run, for the time estimate
        self.t0 = time.monotonic()  # stage start
        self.t_work = None  # first item started in this run
        self.stages: list[str] = []  # kinds of the reduction stages, in script order
        self.durations: dict[str, list[float]] = {}  # kind -> durations of finished stages
        self.t_stage = None

    def _load_total(self) -> None:
        """Read the list of reduction stages (descriptions, in order) from reduce_cals.sh once it exists."""
        script = self.extr / "reduce_cals.sh"
        if not self.total and script.exists():
            self.stages = []
            for line in script.read_text().splitlines():
                if line.startswith("    finish_stage "):
                    try:
                        self.stages.append(_kind(shlex.split(line)[2]))
                    except (ValueError, IndexError):
                        self.stages.append("?")
            self.total = len(self.stages)

    def _eta(self) -> str:
        """`` · ~N min left``. Reduction: remaining stages timed like finished stages of the same
        kind (e.g. 'Reduce individual A frame'), others like the average finished stage;
        extraction: average time per finished frame. Empty if nothing is known yet."""
        if not (self.total and self.ran) or self.t_work is None or self.done >= self.total:
            return ""
        average = (time.monotonic() - self.t_work) / self.ran
        if self.stages and self.durations:
            by_kind = {k: sum(v) / len(v) for k, v in self.durations.items()}
            fallback = sum(sum(v) for v in self.durations.values()) / sum(len(v) for v in self.durations.values())
            left = sum(by_kind.get(k, fallback) for k in self.stages[self.done:]) / 60
        else:
            left = average * (self.total - self.done) / 60
        return f" · ~{left:.0f} min left" if left >= 1 else " · <1 min left"

    def _count(self) -> str:
        return f" ({self.done}/{self.total})" if self.total else ""

    def feed(self, line: str) -> str | None:
        """Return a milestone message for one output ``line``, or None."""
        line = line.strip()
        if line.startswith("Skipping completed stage:"):
            self._load_total()
            self.done += 1
            return None
        if line.startswith("Running stage:"):
            self._load_total()
            self.t_stage = time.monotonic()
            if self.t_work is None:
                self.t_work = self.t_stage
            return None
        if line.startswith("Completed stage:"):
            if self.t_stage is not None:
                kind = _kind(line.split(":", 1)[1])
                self.durations.setdefault(kind, []).append(time.monotonic() - self.t_stage)
            self.done += 1
            self.ran += 1
            return f"{line.split(':', 1)[1].strip()}{self._count()}{self._eta()}"
        m = re.match(r"\[(?:pycrires|hirise) [\d:]+\] (\d+) of (\d+) steps done", line)
        if m:
            self.done, self.total, self.ran = int(m.group(1)), int(m.group(2)), 0
            self.stages = []
            return None
        m = re.match(r"\[(?:pycrires|hirise) [\d:]+\] step \d+/\d+: ", line)
        if m:
            self.t_stage = time.monotonic()
            if self.t_work is None:
                self.t_work = self.t_stage
            return None
        m = re.match(r"\[(pycrires|hirise) [\d:]+\] done (\S+) in", line)
        if m:
            self.done += 1
            self.ran += 1
            return f"{m.group(1)} {m.group(2)}{self._count()}{self._eta()}"
        if line.startswith("[FRAMES]"):
            self.total, self.done, self.ran = int(line.split()[1]), 0, 0
            self.t_work = time.monotonic()
            return f"PSF subtraction started ({self.total} frames)"
        if line.startswith("[FRAME DONE]"):
            self.done += 1
            self.ran += 1
            return f"PSF extracted from frame {line.split()[-1]}{self._count()}{self._eta()}"
        if line.startswith("Saved ") and " rows " in line:
            return "all-rows spectra saved"
        if line.startswith("ERROR") or " ERROR " in line or line.startswith("Traceback"):
            return "ERROR: " + re.sub(r"^(\d\d:\d\d:\d\d\s+)?ERROR:?\s*", "", line)
        return None


_print_lock = threading.Lock()


def _say(name: str, stage: str, text: str) -> None:
    """Print one console line for a night."""
    with _print_lock:
        print(f"[ {name} ] {stage}: {text}", flush=True)


def _run_night(cfg: Config, name: str, stages: list[str], extra: dict[str, list[str]], env: dict[str, str],
               logs: Path, stamp: str, verbose: bool = False) -> tuple[str, str | None, Path | None, float]:
    """Run ``stages`` for one night in child processes. Returns (night, failed stage or None, its log, seconds).

    All output goes to the night's log; the console gets milestone lines
    (every line, prefixed with the night, if ``verbose``).
    """
    start = time.monotonic()
    progress = Progress(name, ProjectLayout(cfg.project).observation(name).extr)
    for stage in stages:
        logfile = logs / f"{name}-{stage}-{stamp}.log"
        cmd = [sys.executable, "-c", _ENTRY, stage, str(cfg.path), "--only", name, *extra.get(stage, [])]
        progress.start(stage)
        _say(name, stage, "started")
        with logfile.open("w") as fh:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env, text=True, errors="replace", bufsize=1)
            for line in proc.stdout:
                fh.write(line)
                if verbose:
                    with _print_lock:
                        print(f"[ {name} ] {line}", end="", flush=True)
                else:
                    message = progress.feed(line)
                    if message:
                        _say(name, stage, message)
            returncode = proc.wait()
        if returncode != 0:
            return name, stage, logfile, time.monotonic() - start
        _say(name, stage, f"finished ({(time.monotonic() - progress.t0) / 60:.0f} min)")
    return name, None, None, time.monotonic() - start


def run_parallel(cfg: Config, stages: list[str], jobs: int, only: list[str] | None = None,
                 extra: dict[str, list[str]] | None = None, verbose: bool = False) -> None:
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
    env = {**os.environ, "SOTHIS_PROCESSES": str(per_job), "PYTHONUNBUFFERED": "1"}
    logs = ProjectLayout(cfg.project).logs
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log.info("== %s for %d night(s), %d at a time, %d process(es) each; logs in %s",
             " + ".join(stages), len(names), jobs, per_job, logs)

    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_run_night, cfg, n, stages, extra or {}, env, logs, stamp, verbose) for n in names]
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
