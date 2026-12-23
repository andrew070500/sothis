"""Star position fit in PSF_subtraction_all_rows.py: failed Gaussian fits must not move the star."""
import ast
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

import sothis

SCRIPT = Path(sothis.__file__).parent / "extraction" / "PSF_subtraction_all_rows.py"
NAMES = {"fit_star_position", "Cubic"}
CONSTANTS = {"MIN_CENTRE_CLIP_PX", "MAX_CENTRE_CLIP_PX", "MIN_CENTRE_FRACTION"}


def _load():
    # The script imports its helpers by file name, so load only what is needed.
    tree = ast.parse(SCRIPT.read_text())
    body = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in CONSTANTS)]
    scope = {"np": np, "curve_fit": curve_fit}
    exec(compile(ast.Module(body, []), str(SCRIPT), "exec"), scope)
    return scope["fit_star_position"], scope["Cubic"]


def _centres(noise=0.03, n=400):
    rng = np.random.default_rng(1)
    wl = np.linspace(4684.0, 4715.0, n)
    true = -1.0 + 0.2 * (wl - wl.mean()) / np.ptp(wl)
    return np.column_stack((wl, true + rng.normal(0, noise, n), np.full(n, noise**2), np.ones(n))), true


def test_clean_order_same_as_plain_cubic_fit():
    fit, cubic = _load()
    rows, _ = _centres()
    popt, used = fit(rows)
    plain, _ = curve_fit(cubic, rows[:, 0], rows[:, 1], sigma=rows[:, 2])
    assert len(used) == len(rows)
    assert np.allclose(cubic(rows[:, 0], *popt), cubic(rows[:, 0], *plain), atol=1e-6)


def test_noise_spikes_with_tiny_variance_are_ignored():
    fit, cubic = _load()
    rows, true = _centres()
    rows[::15, 1] = np.where(np.arange(len(rows[::15])) % 2, 25.0, -20.0)
    rows[::15, 2] = 1e-8
    popt, _ = fit(rows)
    assert np.max(np.abs(cubic(rows[:, 0], *popt) - true)) < 0.1


def test_mostly_noise_uses_the_median_position():
    fit, cubic = _load()
    rows, true = _centres()
    rows[::5, 1], rows[1::5, 1] = 25.0, -20.0
    popt, _ = fit(rows)
    assert np.allclose(popt[:3], 0) and abs(popt[3] - np.median(true)) < 0.1


def test_nothing_to_fit():
    fit, _ = _load()
    assert fit(np.array([]))[0] is None
    assert fit(np.full((10, 4), np.nan))[0] is None
