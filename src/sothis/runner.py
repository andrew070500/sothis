"""Run external commands with live output, a log file and a clear failure."""

from __future__ import annotations

import logging
import os
import shlex
import subprocess
import sys
from collections import deque
from pathlib import Path

log = logging.getLogger("sothis")


class StepFailed(RuntimeError):
    """A step returned a non-zero status. The message says where to look."""


def setup_logging(logfile: Path | None, verbose: bool = False) -> None:
    """Send log messages to stdout and, if ``logfile`` is given, to that file (DEBUG level with ``verbose``)."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile))
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def run(
    cmd: list[str],
    *,
    cwd: Path,
    logfile: Path,
    env: dict[str, str] | None = None,
    what: str | None = None,
) -> None:
    """Run ``cmd`` in ``cwd``, echo and append its output to ``logfile``.

    Raises :class:`StepFailed` with the last lines of output on failure.
    """
    what = what or Path(cmd[0]).name
    full_env = {**os.environ, **(env or {})}
    logfile.parent.mkdir(parents=True, exist_ok=True)
    log.info("%s: %s", what, shlex.join(cmd))
    log.info("  in %s, log %s", cwd, logfile)
    tail: deque[str] = deque(maxlen=25)
    with logfile.open("a") as fh:
        fh.write(f"\n$ cd {shlex.quote(str(cwd))} && {shlex.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=full_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
            tail.append(line.rstrip())
        status = proc.wait()
    if status != 0:
        raise StepFailed(
            f"{what} failed with status {status}. Last output:\n  "
            + "\n  ".join(tail)
            + f"\nFull log: {logfile}"
        )


def require(path: Path, hint: str) -> Path:
    """Fail early with a message that says which input is missing and why."""
    if not path.exists():
        raise StepFailed(f"Missing input: {path}\n  {hint}")
    return path
