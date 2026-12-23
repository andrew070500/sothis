"""Frame averaging in PSF_subtraction_all_rows.py: frames without data are left out."""
import ast
from pathlib import Path

import numpy as np

import sothis

SCRIPT = Path(sothis.__file__).parent / "extraction" / "PSF_subtraction_all_rows.py"


def _weighted_mean():
    # The script imports its helpers by file name, so load only this function.
    tree = ast.parse(SCRIPT.read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "weighted_mean")
    scope = {"np": np}
    exec(compile(ast.Module([func], []), str(SCRIPT), "exec"), scope)
    return scope["weighted_mean"]


def test_failed_frame_does_not_blank_the_bin():
    mean, err = _weighted_mean()(np.array([1.0, np.nan, 3.0]), np.array([1.0, np.nan, 1.0]))
    assert np.isclose(mean, 2.0) and np.isclose(err, np.sqrt(0.5))


def test_empty_bins_ignored():
    mean, err = _weighted_mean()(np.array([1.0, 0.0]), np.array([1.0, 1e6]))
    assert mean == 1.0 and err == 1.0


def test_no_data():
    mean, err = _weighted_mean()(np.array([np.nan, 0.0]), np.array([np.nan, 1e6]))
    assert np.isnan(mean) and err == 1e6
