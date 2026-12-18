"""Tests for the pure-Python runner of the CRIRES_LM Python recipes (no pyesorex/pycpl)."""

import os
import stat
import subprocess
import sys

import pytest

from sothis.adapters.crires_lm import pyrecipe

RECIPES = [
    "cr2res_util_bpm_create",
    "cr2res_util_bpm_create_from_extract",
    "cr2res_util_combine_sky",
    "cr2res_util_slit_curv_sky",
    "cr2res_wave_molecfit_apply",
    "cr2res_wave_molecfit_prepare",
]


@pytest.mark.parametrize("name", RECIPES)
def test_recipes_load_without_cpl(name):
    recipe = pyrecipe.load_recipe(name)
    assert recipe.name == name
    assert len(recipe.parameters) > 0
    assert sys.modules["cpl"].ui.FrameSet is pyrecipe.FrameSet


def test_list_recipes():
    out = subprocess.run([sys.executable, "-m", "sothis.adapters.crires_lm.pyrecipe", "--recipes"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == sorted(RECIPES)


def test_parameter_types_and_settings():
    recipe = pyrecipe.load_recipe("cr2res_wave_molecfit_prepare")
    recipe.parse_parameters({"transmission": "False"})
    assert recipe.parameters["transmission"].value is False
    recipe = pyrecipe.load_recipe("cr2res_util_bpm_create")
    recipe.parse_parameters({"bpm_kappa": "7"})
    assert recipe.parameters["bpm_kappa"].value == 7
    enum = pyrecipe.ParameterEnum("fit_mode", default="2D", alternatives=("1D", "2D"))
    with pytest.raises(ValueError):
        enum.value = "3D"


def test_frameset_from_sof(tmp_path, monkeypatch):
    (tmp_path / "a.fits").write_bytes(b"")
    sof = tmp_path / "x.sof"
    sof.write_text(f"{tmp_path / 'a.fits'} UTIL_CALIB\n# comment\n\nb.fits CAL_FLAT_TW\n")
    monkeypatch.chdir(tmp_path)
    fs = pyrecipe.FrameSet(sof)
    assert [f.tag for f in fs] == ["UTIL_CALIB", "CAL_FLAT_TW"]
    assert fs[0].file == str(tmp_path / "a.fits")


def test_pyesorex_shim_reads_esorex_defaults(tmp_path, monkeypatch):
    fake = tmp_path / "esorex"
    fake.write_text(
        "#!/bin/sh\n"
        "cfg=${1#--create-config=}\n"
        "printf '# comment\\nTMP_PATH=/tmp\\nFIT_WLC=0\\nWLC_CONST=0.5\\nSILENT_EXTERNAL_BINS=TRUE\\n' > \"$cfg\"\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("ESOREX", str(fake))
    pyrecipe.install_cpl_shim()
    from pyesorex.pyesorex import Pyesorex

    esorex = Pyesorex()
    esorex.recipe = "molecfit_model"
    params = esorex.recipe_parameters
    assert params["SILENT_EXTERNAL_BINS"].value is True
    params["WLC_CONST"] = 0
    assert params["WLC_CONST"].value == 0.0 and isinstance(params["WLC_CONST"].value, float)
    params["FIT_WLC"] = "1"
    params["NEW_KEY"] = "x"
    assert [p.name for p in params] == ["TMP_PATH", "FIT_WLC", "WLC_CONST", "SILENT_EXTERNAL_BINS", "NEW_KEY"]


def test_generator_uses_runner(monkeypatch):
    monkeypatch.delenv("SOTHIS_USE_PYESOREX", raising=False)
    from pathlib import Path

    src = (Path(pyrecipe.__file__).parent / "workflow" / "src" / "make_calibration_sofs_patched.py").read_text()
    assert "sothis.adapters.crires_lm.pyrecipe" in src


def test_bpm_order_method_and_msg_indent():
    recipe = pyrecipe.load_recipe("cr2res_util_bpm_create")
    recipe.parse_parameters({"bpm_method": "ORDER"})
    assert recipe.parameters["bpm_method"].value == "ORDER"
    pyrecipe.load_recipe("cr2res_util_slit_curv_sky")
    msg = sys.modules["cpl"].core.Msg
    start = msg.get_config()["indent"]
    msg.increase_indent()
    assert msg.get_config()["indent"] == start + 1
    msg.decrease_indent()


def test_python_wrapper_keeps_venv(tmp_path):
    """The reduction's 'python' must import sothis even when SOTHIS lives in a venv."""
    import types

    from sothis.stages import reduce as red

    cfg = types.SimpleNamespace(reduce=types.SimpleNamespace(molecfit_backend="auto", mf_wlc_max=0.03,
                                                             molecfit_plugins=None))
    dirs = types.SimpleNamespace(root=tmp_path)
    env = red._reduction_env(cfg, dirs)
    wrapper = tmp_path / ".sothis-bin" / "python"
    assert wrapper.is_file() and not wrapper.is_symlink()
    out = subprocess.run(["python", "-c", "import sothis, sys; print(sys.executable)"],
                         env={**os.environ, **env}, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == sys.executable
