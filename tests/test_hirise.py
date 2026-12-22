"""HiRISE reducer: frame staging, version check and conversion of a hipipe product."""
import subprocess

import numpy as np
import pytest
import yaml
from astropy.io import fits

from sothis.adapters.hirise import reducer
from sothis.runner import StepFailed


def make_config(path, star, comp):
    path.write_text(yaml.safe_dump({"files": {
        "star": {"object": star, "background": None},
        "companion": {"object": [[comp, 0]], "background": []}}}))
    return path


def test_stage_links_only_listed_frames(tmp_path):
    src = tmp_path / "eso"
    src.mkdir()
    for n in ("a.fits", "b.fits", "c.fits"):
        (src / n).touch()
    cfg = make_config(tmp_path / "config.yml", ["a.fits"], "b.fits")
    reducer.stage(src, cfg, tmp_path / "work")
    assert sorted(p.name for p in (tmp_path / "work/raw").iterdir()) == ["a.fits", "b.fits"]
    make_config(cfg, ["zz.fits"], "b.fits")
    with pytest.raises(StepFailed, match="zz.fits"):
        reducer.stage(src, cfg, tmp_path / "work")


def test_backgrounds_at_two_positions_are_refused(tmp_path):
    def frame(name, pos):
        hdu = fits.PrimaryHDU()
        hdu.header["HIERARCH ESO INS1 FSEL ABSPOSY"] = pos
        hdu.writeto(tmp_path / name)
        return name
    star = [frame("s.fits", 0.007)]
    same, other = frame("b1.fits", -0.001), frame("b2.fits", -0.212)
    cfg = tmp_path / "config.yml"

    def write(background):
        cfg.write_text(yaml.safe_dump({"files": {"star": {"object": star, "background": background}}}))
    write([same])
    reducer.check_positions(tmp_path, cfg)
    write([other])  # one position only: hipipe accepts it, whatever its value
    reducer.check_positions(tmp_path, cfg)
    write([same, other])
    with pytest.raises(StepFailed, match="star background frames were taken at 2 positions"):
        reducer.check_positions(tmp_path, cfg)


def test_commit_refuses_modified_checkout(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)
    (tmp_path / "hipipe").mkdir()
    (tmp_path / "hipipe/x.py").write_text("a = 1\n")
    git("init")
    git("add", ".")
    git("commit", "-m", "x")
    assert len(reducer.commit_of(tmp_path)) == 40
    (tmp_path / "hipipe/data").mkdir()
    pointer = tmp_path / "hipipe/data/x.fits"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(StepFailed, match="git lfs pull"):
        reducer.commit_of(tmp_path)
    pointer.unlink()
    (tmp_path / "hipipe/x.py").write_text("a = 2\n")
    with pytest.raises(StepFailed, match="local changes"):
        reducer.commit_of(tmp_path)


FAKE_HIPIPE = """
import enum, logging, shutil
from pathlib import Path
class ObjectType(enum.Enum):
    Star = "star"
    Companion = "companion"
class Reduction:
    def __new__(cls, path, calib, models_path=None, log_level=None):
        red = object.__new__(cls)
        red.path, red.total, red._logger = Path(path), 0, logging.getLogger(str(path))
        (red.path / "products").mkdir(exist_ok=True)
        return red
    def combine_data(self, kind, weight=1):
        with open(self.path / "calls.txt", "a") as fh:
            fh.write(kind.value + " ")
        if kind is ObjectType.Companion and (self.path / "stop").exists():
            raise RuntimeError("interrupted")
        self.total += weight
    def export_final_products(self):
        out = self.path / "export"
        out.mkdir(exist_ok=True)
        (out / "total.txt").write_text(str(self.total))
        shutil.copy(Path(__file__).parents[2] / "p.fits", out / "final.fits")
"""
FAKE_UTILS = """
import json
from hipipe import ObjectType
class ReductionParameters:
    def __init__(self, **kw):
        self.kw, self.log_level = kw, "info"
def process_target(red, params):
    red.combine_data(ObjectType.Star, weight=params.kw["extract_window_star"])
    red.combine_data(ObjectType.Companion)
    red.export_final_products()
"""


def hirise_night(tmp_path):
    """A stand-in hipipe checkout and one night: (config, observation, folders)."""
    from types import SimpleNamespace
    make_product(tmp_path / "p.fits")
    repo = tmp_path / "repo"
    (repo / "hipipe").mkdir(parents=True)
    (repo / "hipipe/__init__.py").write_text(FAKE_HIPIPE)
    (repo / "hipipe/utils.py").write_text(FAKE_UTILS)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    for a in (["init"], ["add", "."], ["commit", "-m", "x"]):
        subprocess.run([*git, *a], check=True, capture_output=True)
    for d in ("eso", "n1/calib/final", "models", "out"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "eso/a.fits").touch()
    make_config(tmp_path / "n1/config.yml", ["a.fits"], "a.fits")
    opts = {"hipipe": str(repo), "config": str(tmp_path / "{night}/config.yml"),
            "calib": str(tmp_path / "{night}/calib"), "models": str(tmp_path / "models"),
            "parameters": {"extract_window_star": 60}}
    cfg = SimpleNamespace(extra={"hirise": opts}, reduce=SimpleNamespace(clean=False))
    root = tmp_path / "out"
    dirs = SimpleNamespace(name="n1", root=root, extr=root / "extr", reduction_log=root / "log.txt")
    return cfg, SimpleNamespace(raw=tmp_path / "eso"), dirs


def test_reduce_end_to_end_with_stand_in_hipipe(tmp_path):
    pytest.importorskip("pandas")
    cfg, obs, dirs = hirise_night(tmp_path)
    root, work, state = dirs.root, dirs.extr / "hirise", dirs.extr / ".hirise_state"
    reducer.reduce(cfg, obs, dirs, {})
    assert (root / "star.dat").exists() and (root / PLANET).exists() and (root / ANTI).exists()
    assert (work / "export/total.txt").read_text() == "61"
    assert sorted(p.name for p in state.glob("*.done")) == [
        "00_read_frames.done", "01_combine_data_star.done", "02_combine_data_companion.done",
        "03_export_final_products.done", "04_planet_spectra.done"]
    assert (state / "total").read_text().strip() == "5" and not (state / "reduction.pkl").exists()
    cfg.extra["hirise"]["commit"] = "0" * 8
    with pytest.raises(StepFailed, match="asks for 00000000"):
        reducer.reduce(cfg, obs, dirs, {})


def test_interrupted_night_resumes_and_changed_inputs_restart(tmp_path):
    pytest.importorskip("pandas")
    cfg, obs, dirs = hirise_night(tmp_path)
    work, state = dirs.extr / "hirise", dirs.extr / ".hirise_state"
    work.mkdir(parents=True)
    (work / "stop").touch()
    with pytest.raises(StepFailed, match="interrupted"):
        reducer.reduce(cfg, obs, dirs, {})
    assert len(list(state.glob("*.done"))) == 2
    (work / "stop").unlink()
    reducer.reduce(cfg, obs, dirs, {})
    assert (work / "calls.txt").read_text().split() == ["star", "companion", "companion"]  # star not redone
    assert (work / "export/total.txt").read_text() == "61"
    reducer.reduce(cfg, obs, dirs, {})  # finished: nothing runs
    assert len((work / "calls.txt").read_text().split()) == 3
    cfg.extra["hirise"]["parameters"]["extract_window_star"] = 50
    reducer.reduce(cfg, obs, dirs, {})
    assert (work / "export/total.txt").read_text() == "51"
    # a saved reduction that cannot be read: start again instead of failing
    (state / "04_planet_spectra.done").unlink()
    (state / "03_export_final_products.done").unlink()
    (state / "reduction.pkl").write_bytes(b"cut short")
    reducer.reduce(cfg, obs, dirs, {})
    assert (work / "export/total.txt").read_text() == "51" and len(list(state.glob("*.done"))) == 5


def raw_frame(folder, name, date, mode, setting="H1567"):
    hdu = fits.PrimaryHDU()
    for k, v in {"INSTRUME": "CRIRES", "OBJECT": "x", "DATE-OBS": date, "HIERARCH ESO DPR CATG": "SCIENCE",
                 "HIERARCH ESO INS MODE": mode, "HIERARCH ESO INS WLEN ID": setting,
                 "HIERARCH ESO DET SEQ1 DIT": 30.0}.items():
        hdu.header[k] = v
    folder.mkdir(exist_ok=True)
    hdu.writeto(folder / name)


def test_auto_recognises_hirise_frames(tmp_path, capsys):
    from sothis.cli import main
    from sothis.config import Config
    from sothis.stages.reduce import reducer_for, resolve
    from sothis.layout import ProjectLayout
    raw_frame(tmp_path / "hi", "a.fits", "2024-10-25T05:38:35", "HIRISE")
    raw_frame(tmp_path / "slit", "a.fits", "2024-10-26T05:38:35", "SPEC")
    raw_frame(tmp_path / "pool", "a.fits", "2024-10-25T05:38:35", "HIRISE")
    raw_frame(tmp_path / "pool", "b.fits", "2024-11-22T04:31:00", "HIRISE")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({
        "target": {"name": "bet Pic", "planets": ["b"]}, "project": str(tmp_path / "proj"),
        "observations": [{"raw": str(tmp_path / "hi")}, {"raw": str(tmp_path / "slit")},
                         {"raw": str(tmp_path / "pool"), "name": "n", "setting": "H1567", "exposure_time": 1200},
                         {"raw": str(tmp_path / "pool")}]}))
    cfg = Config.load(path)
    assert [reducer_for(cfg, o).name for o in cfg.observations[:3]] == ["hirise", "pycrires", "hirise"]
    with pytest.raises(StepFailed, match="several nights.*2024-10-24, 2024-11-21"):
        resolve(cfg.observations[3], ProjectLayout(cfg.project))
    # status counts the HiRISE steps
    state = tmp_path / "proj/2024-10-25_H1567/extr/.hirise_state"
    state.mkdir(parents=True)
    (state / "total").write_text("17\n")
    (state / "00_read_frames.done").touch()
    main(["status", str(path)])
    assert "1/17" in next(x for x in capsys.readouterr().out.splitlines() if x.startswith("2024-10-25_H1567"))


def test_progress_lines_of_hirise_steps(tmp_path):
    from sothis.parallel import Progress
    p = Progress("n", tmp_path)
    p.start("reduce")
    assert p.feed("[hirise 10:00:00] 2 of 17 steps done; next: combine_data_companion") is None
    assert p.feed("[hirise 10:00:00] step 3/17: combine_data_companion") is None
    assert p.feed("[hirise 10:00:09] done combine_data_companion in 9 s").startswith(
        "hirise combine_data_companion (3/17)")


PLANET = "postavg_planet_spectrum_bgsub_nomodel_0.dat"
ANTI = "postavg_planet_spectrum_bgsub_anti_nomodel_0.dat"


def make_product(path):
    """Synthetic hipipe product: 3000 pixels in two orders, one NaN in the planet."""
    n, rng = 3000, np.random.default_rng(1)
    wave = np.concatenate([np.linspace(1430, 1440, n // 2), np.linspace(1460, 1470, n // 2)])

    def table(name, **cols):
        return fits.BinTableHDU.from_columns(
            [fits.Column(name=k, format="D", array=v) for k, v in cols.items()], name=name)

    def sci(name, signal):
        return table(name, signal=signal, noise=np.ones(n), weight=np.ones(n))

    comp = 5 + rng.normal(size=n)
    comp[7] = np.nan
    fits.HDUList([fits.PrimaryHDU(), table("WAVE", recalibrated=wave),
                  sci("STAR,OFFSET0,SCI", np.full(n, 1000.0)), sci("COMP,OFFSET0,SCI", comp),
                  sci("COMP,OFFSET0,REF0", 2 + rng.normal(size=n))]).writeto(path)
    return n


def test_product_conversion(tmp_path):
    pytest.importorskip("pandas")
    from sothis.adapters.hirise import worker
    n = make_product(tmp_path / "p.fits")
    worker.write_spectra(tmp_path / "p.fits", tmp_path)
    planet = np.loadtxt(tmp_path / PLANET)
    anti = np.loadtxt(tmp_path / ANTI)
    assert len(planet) == n - 1 and len(anti) == n
    assert abs(planet[:, 1].mean()) < 1e-4          # baseline removed
    assert np.allclose(planet[:, 2], 1e-3)          # noise / star
    assert np.isclose(anti[:, 1].std(), planet[500:, 1].std())


def test_installed_hipipe_is_the_default(tmp_path, monkeypatch):
    """Without ``hipipe:`` the installed package is used; its git-lfs placeholders are replaced once."""
    import hashlib
    from types import SimpleNamespace
    root, bin_ = tmp_path / "site", tmp_path / "bin"
    data = root / "hipipe/data"
    data.mkdir(parents=True)
    bin_.mkdir()
    real = b"SIMPLE  = the real file"
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(real).hexdigest()}\nsize 23\n"
    (data / "Vega.fits").write_text(pointer)
    cfg = SimpleNamespace(extra={"hirise": {}})
    monkeypatch.setattr(reducer, "installed", lambda cfg: (root, "abc123"))
    monkeypatch.setattr(reducer, "pinned", lambda: "hipipe @ git+https://x.org/h.git@def456")
    with pytest.raises(StepFailed, match="force-reinstall --no-deps 'hipipe @ git.*def456'"):
        reducer.find_hipipe(cfg)
    monkeypatch.setattr(reducer, "pinned", lambda: "hipipe @ git+https://x.org/h.git@abc123")
    monkeypatch.setenv("PATH", f"{bin_}:/usr/bin:/bin")
    answer = tmp_path / "answer"
    (bin_ / "git-lfs").write_text(f'#!/bin/sh\ncat > /dev/null\necho x >> "{tmp_path}/calls"\ncat "{answer}"\n')
    (bin_ / "git-lfs").chmod(0o755)
    answer.write_bytes(b"<html>an error page</html>")
    with pytest.raises(StepFailed, match="Could not download hipipe's data file Vega.fits"):
        reducer.find_hipipe(cfg)
    assert (data / "Vega.fits").read_text() == pointer  # a bad download changes nothing
    answer.write_bytes(real)
    assert reducer.find_hipipe(cfg) == (root, "abc123")
    assert (data / "Vega.fits").read_bytes() == real and len(list(data.iterdir())) == 1
    reducer.find_hipipe(cfg)
    assert len((tmp_path / "calls").read_text().split()) == 2  # not downloaded again
    (data / "Vega.fits").write_text(pointer)
    monkeypatch.setattr(reducer.shutil, "which", lambda name: None)
    with pytest.raises(StepFailed, match="git-lfs, which is not installed"):
        reducer.find_hipipe(cfg)
    monkeypatch.setattr(reducer, "installed", lambda cfg: None)
    with pytest.raises(StepFailed, match="hipipe is not installed"):
        reducer.find_hipipe(cfg)
