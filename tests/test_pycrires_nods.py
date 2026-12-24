"""K/H/J: both nod positions are reduced and combined, and the parallel wavelength pass equals pycrires."""
import types

import numpy as np
import pytest

from sothis.adapters.pycrires import wavelength_pass, worker


def _options(**given):
    return {**worker.DEFAULTS, **given}


def _names(**given):
    return [n for n, _ in worker.build_steps(_options(**given), {})]


def test_nod_option():
    assert worker.nods(_options()) == ["A", "B"]
    assert worker.nods(_options(nod="b")) == ["B"]
    with pytest.raises(SystemExit):
        worker.nods(_options(nod="C"))


def test_second_nod_keeps_the_steps_of_the_first():
    one, two = _names(nod="A"), _names()
    n = one.index("planet_spectra")
    assert two[:n] == one[:n]
    assert "remove_systematics_nod_B" in two and "star_spectrum_combined" in two
    assert two[-2:] == one[-2:] == ["planet_spectra", "all_rows_spectra"]


def _finish(state, **given):
    for i, n in enumerate(_names(**given)):
        (state / f"{i:02d}_{n}.done").write_text("")


def _done(state):
    return {f.stem.split("_", 1)[1] for f in state.glob("*.done")}


def test_changing_the_nods_rewrites_the_final_files(tmp_path):
    _finish(tmp_path, nod="A")  # a night from before the option had a record
    worker.nod_changed(tmp_path, _options(nod="A"))
    assert {"star_spectrum", "planet_spectra"} <= _done(tmp_path)
    worker.nod_changed(tmp_path, _options())
    assert not {"star_spectrum", "planet_spectra", "all_rows_spectra"} & _done(tmp_path)
    assert {"obs_nodding", "remove_systematics"} <= _done(tmp_path)
    _finish(tmp_path)
    worker.nod_changed(tmp_path, _options(nod="A"))
    assert not {"star_spectrum", "planet_spectra", "all_rows_spectra"} & _done(tmp_path)
    assert "remove_systematics_nod_B" in _done(tmp_path)
    worker.nod_changed(tmp_path, _options(nod="B"))
    assert "obs_nodding" in _done(tmp_path) and "custom_extract_2d" not in _done(tmp_path)


def _grid(shift):
    """Two pieces (detector/order) whose wavelengths overlap, sorted by wavelength."""
    wave = np.concatenate([np.linspace(2000, 2010, 50), np.linspace(2009, 2020, 50)]) + shift
    order = np.argsort(wave)
    return dict(wave=wave[order], piece=(np.arange(100) // 50)[order])


def test_interpolation_between_the_nods():
    a, b = _grid(0.0), _grid(0.03)
    values = np.array([3 * b["wave"] + 1, b["wave"] + 1000.0 * b["piece"]])
    out = worker.on_wavelengths_of(a, b, values)
    ok = np.isfinite(out[0])
    assert ok.sum() >= 97 and not ok[0]  # only the ends are missing
    assert np.allclose(out[0][ok], 3 * a["wave"][ok] + 1)
    assert np.allclose(out[1][ok], a["wave"][ok] + 1000.0 * a["piece"][ok])  # pieces are not mixed


def test_combination():
    one = (np.array([1.0, 2.0, np.nan]), np.array([0.1, 0.1, 0.1]), np.array([0.2, 0.2, 0.2]))
    two = (np.array([3.0, np.nan, np.nan]), np.array([0.1, 0.1, 0.1]), np.array([0.2, 0.2, 0.2]))
    assert worker.combine([one]) is one
    flux, err, scatter = worker.combine([one, two])
    assert np.allclose(flux[:2], [2.0, 2.0]) and np.isnan(flux[2])
    assert np.allclose(err[:2], [0.1 / np.sqrt(2), 0.1]) and np.isnan(err[2])
    assert np.allclose(scatter[:2], [0.2 / np.sqrt(2), 0.2])


def _telluric():
    x = np.linspace(1995.0, 2015.0, 8001)
    y = np.ones_like(x)
    for line in np.random.default_rng(1).uniform(1996, 2014, 60):
        y -= 0.4 * np.exp(-0.5 * ((x - line) / 0.02) ** 2)
    return x, np.clip(y, 0, 1)


def test_wavelength_pass_equals_pycrires():
    pipeline = pytest.importorskip("pycrires.pipeline")

    x, y = _telluric()
    wave = np.linspace(2000.0, 2010.0, 2048)
    spec = np.interp(wave + 0.04, x, y) * 100
    spec[300] = np.nan
    wavelength_pass._start(x, y)
    mine = wavelength_pass.best_solution((spec, wave, 0.02, 11, 201))
    _, theirs, _ = pipeline.Pipeline._xcor_wavelength_solution(
        types.SimpleNamespace(), spec, wave, np.column_stack((x, y)), accuracy=0.02, n_grid=11)
    assert np.allclose(mine, theirs, rtol=1e-12, atol=1e-15)
    assert abs(mine[0]) > 0.02  # the shift was found
