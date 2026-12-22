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
class Reduction:
    def __init__(self, path, calib, models_path=None, log_level=None):
        self.path = path
"""
FAKE_UTILS = """
import json, shutil
from pathlib import Path
class ReductionParameters:
    def __init__(self, **kw):
        self.kw, self.log_level = kw, "info"
def process_target(red, params):
    out = Path(red.path) / "export"
    out.mkdir(exist_ok=True)
    (out / "params.json").write_text(json.dumps(params.kw))
    shutil.copy(Path(__file__).parents[2] / "p.fits", out / "final.fits")
"""


def test_reduce_end_to_end_with_stand_in_hipipe(tmp_path):
    pytest.importorskip("pandas")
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
    cfg = SimpleNamespace(extra={"hirise": opts})
    root = tmp_path / "out"
    dirs = SimpleNamespace(name="n1", root=root, extr=root / "extr", reduction_log=root / "log.txt")
    reducer.reduce(cfg, SimpleNamespace(raw=tmp_path / "eso"), dirs, {})
    assert (root / "star.dat").exists() and (root / PLANET).exists() and (root / ANTI).exists()
    assert '"extract_window_star": 60' in (root / "extr/hirise/export/params.json").read_text()
    opts["commit"] = "0" * 8
    with pytest.raises(StepFailed, match="asks for 00000000"):
        reducer.reduce(cfg, SimpleNamespace(raw=tmp_path / "eso"), dirs, {})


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
