"""Run external commands with live output, a log file and a clear failure."""

from __future__ import annotations

import io
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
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


_COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def _echo_output(stream, fh, tail: deque[str], every: float = 60.0) -> None:
    """Show the output of a command, write it to its log ``fh`` and keep the last lines in ``tail``.

    A line ending in a carriage return is a progress counter. On a terminal each one replaces the
    one before; in the log, and when the output goes to a file, only one per ``every`` seconds is written.
    """
    terminal = sys.stdout.isatty()
    counter_shown = False  # the cursor is on a line with a counter
    last_kept = time.monotonic()
    for line in stream:
        if line.endswith("\r"):
            text = line.rstrip()
            if not text:
                continue
            if terminal:
                width = shutil.get_terminal_size().columns - 1
                plain = _COLOUR.sub("", text)
                # a counter wider than the terminal would wrap and fill the screen
                sys.stdout.write("\r" + (text if len(plain) <= width else plain[:width]) + "\x1b[K")
                sys.stdout.flush()
                counter_shown = True
            if time.monotonic() - last_kept >= every:
                last_kept = time.monotonic()
                fh.write(text + "\n")
                if not terminal:
                    sys.stdout.write(text + "\n")
            continue
        if line.endswith("\r\n"):
            line = line[:-2] + "\n"
        if counter_shown:
            sys.stdout.write("\r\x1b[K")
            counter_shown = False
        sys.stdout.write(line)
        fh.write(line)
        tail.append(line.rstrip())
    if counter_shown:  # stopped in the middle of a counter: leave it readable
        sys.stdout.write("\n")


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
        )
        assert proc.stdout is not None
        # newline="": keep the carriage returns of progress counters
        _echo_output(io.TextIOWrapper(proc.stdout, newline=""), fh, tail)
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
