"""Output of the commands SOTHIS runs: progress counters stay on one line."""
import io
import sys

import pytest

from sothis import runner

SCRIPT = r"""
import sys
for i in range(5):
    print(f"count {i}", end="\r", flush=True)
    if i == 2:
        print("[ WARNING ] odd chunk")
print("Done")
sys.exit(int(sys.argv[1]))
"""


class Terminal(io.StringIO):
    def isatty(self):
        return True


def run(tmp_path, monkeypatch, out, status=0, script=SCRIPT):
    monkeypatch.setattr(sys, "stdout", out)
    logfile = tmp_path / "x.log"
    (tmp_path / "x.py").write_text(script)
    runner.run([sys.executable, "x.py", str(status)], cwd=tmp_path, logfile=logfile, what="x")
    return out.getvalue(), logfile.read_text().split("\n", 2)[2]


def test_counter_stays_on_one_line_in_a_terminal(tmp_path, monkeypatch):
    shown, log = run(tmp_path, monkeypatch, Terminal())
    assert all(f"\rcount {i}\x1b[K" in shown for i in range(5))
    # the counter is wiped before a warning, which gets its own line
    assert "\r\x1b[K[ WARNING ] odd chunk\n" in shown and shown.endswith("\r\x1b[KDone\n")
    assert shown.count("\n") == 2
    assert log == "[ WARNING ] odd chunk\nDone\n"


def test_no_counter_in_a_file(tmp_path, monkeypatch):
    shown, log = run(tmp_path, monkeypatch, io.StringIO())
    assert shown == log == "[ WARNING ] odd chunk\nDone\n"


def test_long_steps_still_show_life_in_a_file():
    out, tail = io.StringIO(), []
    runner._echo_output(["1%\r", "2%\r", "end\r\n"], out, tail, every=0)
    assert out.getvalue() == "1%\n2%\nend\n" and tail == ["end"]


def test_wide_counter_is_cut(tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "20")
    shown, _ = run(tmp_path, monkeypatch, Terminal(), script=r"print('\033[95m' + 'x' * 50, end='\r'); print('end')")
    assert "\r" + "x" * 19 + "\x1b[K" in shown and "x" * 20 not in shown


def test_failure_message_has_no_counter(tmp_path, monkeypatch):
    with pytest.raises(runner.StepFailed) as failed:
        run(tmp_path, monkeypatch, io.StringIO(), status=3)
    assert "status 3" in str(failed.value) and "odd chunk" in str(failed.value) and "count" not in str(failed.value)
