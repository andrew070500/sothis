"""extract.apply_flat: off by default, checked, and passed to the extraction script."""
import pytest

from sothis.config import Config, ConfigError
from sothis.layout import ProjectLayout
from sothis.runner import StepFailed
from sothis.stages import extract

BASE = {"target": "bet Pic", "observations": [{"name": "2022-04-05_M4368"}]}


def command(tmp_path, monkeypatch, flat_exists=True, **settings):
    """The extraction command SOTHIS would run."""
    cfg = Config.from_dict({**BASE, "project": str(tmp_path / "p"), "extract": settings}, base=tmp_path)
    dirs = ProjectLayout(cfg.project).observation("2022-04-05_M4368")
    dirs.extr.mkdir(parents=True)
    names = ["cr2res_obs_nodding_trace_wave_A.fits", "cr2res_util_calib_science_AmB_indiv_0.fits"]
    for name in names + [extract.FLAT] * flat_exists:
        (dirs.extr / name).touch()
    calls = []
    monkeypatch.setattr(extract, "run", lambda cmd, **k: calls.append(cmd))
    extract.extract_observation(cfg, dirs)
    return calls[0]


def test_off_by_default(tmp_path, monkeypatch):
    assert "--flat" not in command(tmp_path, monkeypatch, flat_exists=False)


def test_on(tmp_path, monkeypatch):
    assert "--flat" in command(tmp_path, monkeypatch, apply_flat=True)


def test_missing_flat_is_named(tmp_path, monkeypatch):
    with pytest.raises(StepFailed, match="normflat"):
        command(tmp_path, monkeypatch, flat_exists=False, apply_flat=True)


def test_value_is_checked(tmp_path):
    with pytest.raises(ConfigError, match="apply_flat"):
        Config.from_dict({**BASE, "project": "p", "extract": {"apply_flat": "yes please"}}, base=tmp_path)
