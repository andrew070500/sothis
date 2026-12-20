"""Tests for running several nights at once (--jobs) and raw-folder patterns in the config."""

import pytest
import yaml

from sothis import parallel
from sothis.config import Config, ConfigError
from sothis.runner import StepFailed


def _cfg(tmp_path, observations):
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump({"target": {"name": "bet Pic"}, "project": str(tmp_path / "proj"),
                                 "observations": observations}))
    return Config.load(p)


def test_raw_pattern_expands_to_folders(tmp_path):
    for n in ("2022-04-05", "2022-04-11", "2023-01-01"):
        (tmp_path / "ESO" / n).mkdir(parents=True)
    (tmp_path / "ESO" / "notes.txt").write_text("")
    cfg = _cfg(tmp_path, [{"raw": str(tmp_path / "ESO" / "2022-*"), "setting": "M4368"}])
    assert [o.raw.name for o in cfg.observations] == ["2022-04-05", "2022-04-11"]
    assert all(o.setting == "M4368" for o in cfg.observations)


def test_raw_pattern_errors(tmp_path):
    with pytest.raises(ConfigError, match="no folder matches"):
        _cfg(tmp_path, [{"raw": str(tmp_path / "nothing*")}])
    (tmp_path / "a1").mkdir()
    with pytest.raises(ConfigError, match="'name' cannot be used"):
        _cfg(tmp_path, [{"raw": str(tmp_path / "a*"), "name": "x"}])


def test_processes_per_job(monkeypatch):
    monkeypatch.setenv("SOTHIS_PROCESSES", "16")
    assert parallel.processes_per_job(4) == 4
    assert parallel.processes_per_job(32) == 1


def test_run_parallel_runs_every_night_and_reports_failures(tmp_path, monkeypatch):
    names = ["n1", "n2", "bad", "n4"]
    cfg = _cfg(tmp_path, [{"name": n} for n in names])
    record = tmp_path / "calls.txt"
    # stand-in for 'sothis <stage> <config> --only <night>': record the call, fail for night 'bad'
    monkeypatch.setattr(parallel, "_ENTRY", (
        "import os, sys; a = sys.argv[1:]; "
        f"open({str(record)!r}, 'a').write(a[0] + ' ' + a[3] + ' ' + os.environ['SOTHIS_PROCESSES'] + chr(10)); "
        "sys.exit(1 if a[3] == 'bad' else 0)"))
    monkeypatch.setenv("SOTHIS_PROCESSES", "8")
    with pytest.raises(StepFailed, match="1 of 4 night"):
        parallel.run_parallel(cfg, ["reduce", "extract"], jobs=2)
    calls = sorted(record.read_text().split("\n")[:-1])
    # every good night reduced and extracted; the failed one stops after reduce; 8 cores / 2 jobs = 4
    assert calls == sorted([f"{s} {n} 4" for n in ("n1", "n2", "n4") for s in ("reduce", "extract")]
                           + ["reduce bad 4"])
    logs = list((tmp_path / "proj" / "logs").glob("bad-reduce-*.log"))
    assert len(logs) == 1


def test_only_filters_nights(tmp_path):
    cfg = _cfg(tmp_path, [{"name": "a"}, {"name": "b"}, {"name": "c", "skip": True}])
    assert parallel.night_names(cfg) == ["a", "b"]
    assert parallel.night_names(cfg, only=["b"]) == ["b"]


def test_progress_milestones_and_eta(tmp_path, monkeypatch):
    extr = tmp_path / "extr"
    (extr / ".reduction_state").mkdir(parents=True)
    (extr / "reduce_cals.sh").write_text("    finish_stage a\n    finish_stage b\n    finish_stage c\n")
    p = parallel.Progress("n1", extr)
    p.start("reduce")
    assert p.feed("Skipping completed stage: Darks") is None
    assert p.feed("Running stage: Flats") is None
    msg = p.feed("Completed stage: Flats")
    assert msg.startswith("Flats (2/3)")
    p.start("extract")
    assert p.feed("[FRAMES] 4") == "PSF subtraction started (4 frames)"
    assert p.feed("[FRAME DONE] 2").startswith("PSF extracted from frame 2 (1/4)")
    assert p.feed("random chatter") is None
    assert p.feed("12:00:00 ERROR   something broke") == "ERROR: something broke"


def test_summary_mode_only_for_several_nights(tmp_path):
    from sothis import cli

    one = _cfg(tmp_path, [{"name": "a"}])
    two = _cfg(tmp_path, [{"name": "a"}, {"name": "b"}])
    args = cli.build_parser().parse_args(["run", "x.yaml"])
    assert not cli._summary_mode(one, args)
    assert cli._summary_mode(two, args)
    assert not cli._summary_mode(two, cli.build_parser().parse_args(["run", "x.yaml", "-v"]))
    assert cli._summary_mode(one, cli.build_parser().parse_args(["run", "x.yaml", "-q"]))
    assert cli._summary_mode(one, cli.build_parser().parse_args(["extract", "x.yaml", "-j", "2"]))


def test_outdated_inputs(tmp_path):
    import os

    from sothis.stages.analyse import _outdated

    out, a = tmp_path / "out", tmp_path / "a"
    assert _outdated(out, a)
    a.write_text("1"); out.write_text("x")
    os.utime(a, (1000, 1000)); os.utime(out, (2000, 2000))
    assert not _outdated(out, a)
    os.utime(a, (3000, 3000))
    assert _outdated(out, a)


def test_crashed_extraction_is_redone(tmp_path, monkeypatch):
    from sothis.layout import ProjectLayout
    from sothis.stages import extract

    cfg = _cfg(tmp_path, [{"name": "n1"}])
    cfg.extract.extraction = "planets"
    dirs = ProjectLayout(cfg.project).observation("n1")
    dirs.extr.mkdir(parents=True)
    (dirs.extr / "cr2res_obs_nodding_trace_wave_A.fits").write_text("")
    (dirs.extr / "cr2res_util_calib_science_AmB_indiv_1.fits").write_text("")
    (dirs.root / "postavg_planet_spectrum_bgsub_nomodel_0.dat").write_text("")  # left by a crash
    (dirs.root / ".extract_planets.running").write_text("")
    calls = []
    monkeypatch.setattr(extract, "run", lambda *a, **k: calls.append(a))
    extract.extract_observation(cfg, dirs)
    assert len(calls) == 1 and not (dirs.root / ".extract_planets.running").exists()
    extract.extract_observation(cfg, dirs)  # finished now: skipped
    assert len(calls) == 1


def test_reducer_chosen_per_night(tmp_path):
    from sothis.stages.reduce import reducer_for

    cfg = _cfg(tmp_path, [{"name": "2022-04-11_M4368"}, {"name": "2021-11-11_K2166"},
                          {"name": "2023-01-01_L3340", "reducer": "pycrires"}])
    assert cfg.reduce.reducer == "auto"
    names = [reducer_for(cfg, o).name for o in cfg.observations]
    assert names == ["crires_lm", "pycrires", "pycrires"]
    cfg.reduce.reducer = "crires_lm"  # global choice still wins over auto
    assert reducer_for(cfg, cfg.observations[1]).name == "crires_lm"


def test_eta_uses_stage_kinds(tmp_path, monkeypatch):
    extr = tmp_path / "extr"
    extr.mkdir()
    lines = ["    finish_stage 01 'Create master dark'"] + [
        f"    finish_stage 16_{i} 'Reduce individual A frame {i:04d}'" for i in range(10)]
    (extr / "reduce_cals.sh").write_text("\n".join(lines) + "\n")
    now = [0.0]
    monkeypatch.setattr(parallel.time, "monotonic", lambda: now[0])
    p = parallel.Progress("n", extr)
    p.start("reduce")
    p.feed("Running stage: Create master dark")
    now[0] = 600  # dark: 10 min
    p.feed("Completed stage: Create master dark")
    p.feed("Running stage: Reduce individual A frame 0000")
    now[0] = 610  # one frame: 10 s
    msg = p.feed("Completed stage: Reduce individual A frame 0000")
    assert msg.endswith("(2/11) · ~2 min left")  # 9 frames x 10 s, not 9 x 5 min


def test_finished_reduction_is_skipped(tmp_path):
    from sothis.layout import ProjectLayout
    from sothis.stages.reduce import reduction_complete

    cfg = _cfg(tmp_path, [{"name": "2022-04-11_M4368"}])
    dirs = ProjectLayout(cfg.project).observation("2022-04-11_M4368")
    (dirs.extr / ".reduction_state").mkdir(parents=True)
    (dirs.extr / "reduce_cals.sh").write_text("    finish_stage a 'A'\n    finish_stage b 'B'\n")
    (dirs.extr / ".reduction_state" / "a.done").write_text("")
    assert not reduction_complete(dirs)
    (dirs.extr / ".reduction_state" / "b.done").write_text("")
    assert reduction_complete(dirs)


def test_compressed_download_is_reported(tmp_path):
    from sothis.layout import ProjectLayout
    from sothis.stages.reduce import resolve

    raw = tmp_path / "ESO" / "night"
    raw.mkdir(parents=True)
    (raw / "CRIRE.2025-09-27T01:00:00.000.fits.Z").write_bytes(b"\x1f\x9d")
    cfg = _cfg(tmp_path, [{"raw": str(raw)}, {"name": "2022-04-11_M4368"}])
    with pytest.raises(StepFailed, match="uncompress"):
        resolve(cfg.observations[0], ProjectLayout(cfg.project))
    assert parallel.night_names(cfg) == ["2022-04-11_M4368"]  # the other nights still run


def test_stage_raw_removes_dangling_links(tmp_path):
    import os
    from sothis.adapters.pycrires.reducer import stage_raw
    src = tmp_path / "eso"; src.mkdir()
    raw = tmp_path / "raw"; raw.mkdir()
    os.symlink(tmp_path / "gone.fits", raw / "CRIRES_OBS_SLIT273_0029.fits")
    (src / "a.fits").write_bytes(b"")
    stage_raw(src, raw)
    assert sorted(p.name for p in raw.iterdir()) == ["a.fits"]


def test_stage_raw_skips_other_settings(tmp_path):
    import os
    from astropy.io import fits
    from sothis.adapters.pycrires.reducer import stage_raw
    src = tmp_path / "eso"; src.mkdir()
    raw = tmp_path / "raw"; raw.mkdir()
    for name, wl in (("k.fits", "K2192"), ("y.fits", "Y1029"), ("dark.fits", None)):
        h = fits.Header()
        if wl:
            h["HIERARCH ESO INS WLEN ID"] = wl
        fits.PrimaryHDU(header=h).writeto(src / name)
    os.symlink(src / "y.fits", raw / "old_y.fits")  # from an earlier run
    stage_raw(src, raw, "K2192")
    assert sorted(p.name for p in raw.iterdir()) == ["dark.fits", "k.fits"]


def test_progress_pycrires_steps(tmp_path):
    from sothis.parallel import Progress
    p = Progress("n", tmp_path)
    assert p.feed("[pycrires 10:00:00] 3 of 27 steps done; next: trace") is None
    assert p.feed("[pycrires 10:00:01] step 4/27: trace") is None
    msg = p.feed("[pycrires 10:00:09] done trace in 8 s")
    assert msg.startswith("pycrires trace (4/27)")


def test_common_trace_orders(tmp_path):
    import numpy as np
    from astropy.io import fits
    from sothis.adapters.pycrires.worker import common_trace_orders
    hdus = [fits.PrimaryHDU()]
    for orders in ([2, 3, 4, 8], [2, 3, 4], [2, 3, 4]):
        col = fits.Column(name="Order", format="J", array=np.array(orders))
        hdus.append(fits.BinTableHDU.from_columns([col]))
    f = tmp_path / "cr2res_obs_nodding_trace_wave_A_000.fits"
    fits.HDUList(hdus).writeto(f)
    msgs = common_trace_orders(tmp_path)
    assert len(msgs) == 1
    with fits.open(f) as h:
        assert [list(h[d].data["Order"]) for d in (1, 2, 3)] == [[2, 3, 4]] * 3
    assert (tmp_path / "cr2res_obs_nodding_trace_wave_A_000.orig.fits").exists()
    assert common_trace_orders(tmp_path) == []
