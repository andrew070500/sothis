"""First wavelength pass of the K/H/J reduction, with its rows in parallel.

pycrires ``correct_wavelengths_2d`` compares every slit row of every exposure with the
telluric model on a grid of 51 x 51 x 51 wavelength solutions, one row after the other, which
takes many hours per night. The rows do not depend on each other. This module does the same
calculation (same grid, same formula, same choice of the best solution) in several processes,
and in slices of the grid that need little memory.
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

_TELLURIC: dict[str, np.ndarray] = {}


def _start(wave: np.ndarray, transmission: np.ndarray) -> None:
    """Give a worker process the telluric model."""
    _TELLURIC.update(wave=wave, transmission=transmission)


def best_solution(job) -> tuple[float, float, float]:
    """Best (offset, stretch, quadratic term) for one row, as pycrires ``_xcor_wavelength_solution``."""
    from scipy.signal import savgol_filter

    spec, wavel, accuracy, n_grid, window = job
    spec, wavel = spec[10:-10], wavel[10:-10]
    bad = np.isnan(spec) + (spec < 0.0)
    window = min([window, 2 * (np.sum(~bad) // 2) - 1])
    continuum = savgol_filter(spec[~bad], window_length=window, polyorder=2, mode="interp")
    flat = (spec[~bad] - continuum)[10:-10]  # the edges sometimes give problems
    used = wavel[~bad][10:-10]
    length = wavel[-1] - np.mean(wavel)

    def grid(step, centre=0.0):
        return np.linspace(centre - step * n_grid / 2, centre + step * n_grid / 2, n_grid)

    offsets, stretches, terms = grid(accuracy), grid(accuracy / length, 1.0), grid(accuracy / length**2)
    mean = np.mean(wavel)
    d = used - mean
    curved = terms[:, np.newaxis] * d**2
    x, y = _TELLURIC["wave"], _TELLURIC["transmission"]
    best, solution = -np.inf, None
    for offset in offsets:
        for stretch in stretches:
            shifted = stretch * d + mean + offset + curved
            if shifted.min() < x[0] or shifted.max() > x[-1]:
                raise ValueError("The telluric model does not cover the wavelengths of the spectrum")
            match = (np.interp(shifted, x, y) - 1.0) @ flat
            k = int(np.argmax(match))
            if match[k] > best:  # the first maximum, as np.argmax over the whole grid
                best, solution = match[k], (offset, stretch, terms[k])
    if solution is None:  # no usable pixel: np.argmax of NaN values is the first grid point
        solution = (offsets[0], stretches[0], terms[0])
    return solution


def correct_rows(pipe, nod: str, accuracy: float, processes: int, say=print, n_grid: int = 51,
                 window: int = 201, minimum_strength: float = 0.005) -> None:
    """Same files as ``pipe.correct_wavelengths_2d(nod, "fit_gaussian", accuracy, collapse_spatially=False, collapse_exposures=False)``."""
    from astropy.io import fits

    product = Path(pipe.product_folder)
    out = product / "correct_wavelengths_2d"
    out.mkdir(parents=True, exist_ok=True)
    telluric = np.loadtxt(Path(pipe.calib_folder) / "run_skycalc" / "transm_spec.dat")
    x, y = np.ascontiguousarray(telluric[:, 0]), np.ascontiguousarray(telluric[:, 1])
    files = sorted(glob.glob(str(product / "fit_gaussian" / f"*_{nod}_*.fits")))
    if not files:
        raise SystemExit(f"No nod-{nod} files in {product / 'fit_gaussian'}")
    say(f"nod {nod}: wavelength correction of {len(files)} exposures with {processes} processes")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")  # one thread per process
    with mp.get_context("spawn").Pool(processes, initializer=_start, initargs=(x, y)) as pool:
        for n, name in enumerate(files, 1):
            with fits.open(name, memmap=False) as hdu:
                spec, wave = hdu["SPEC"].data, hdu["WAVE"].data
                rows = []
                for det in range(spec.shape[0]):
                    for order in range(spec.shape[1]):
                        w = wave[det, order]
                        inside = (x > np.min(w)) * (x < np.max(w))
                        if np.std(y[inside]) < minimum_strength:
                            say(f"WARNING detector {det + 1}, order {order}: not enough telluric lines, "
                                "the wavelengths of the ESO pipeline are kept")
                            continue
                        rows += [(det, order, row) for row in range(spec.shape[2])]
                jobs = [(spec[r].astype(float), wave[r].astype(float), accuracy, n_grid, window) for r in rows]
                solutions = pool.map(best_solution, jobs, chunksize=4)
                for r, (offset, stretch, term) in zip(rows, solutions):
                    w = wave[r].astype(float)
                    d = w - np.mean(w)
                    wave[r] = np.mean(w) + offset + stretch * d + term * d**2
                target = out / (Path(name).stem.replace("_corr", "") + "_corr.fits")
                hdu.writeto(target, overwrite=True)
            pipe._update_files(f"CORRECT_WAVELENGTHS_2D_{nod}", str(target))
            say(f"nod {nod}: exposure {n}/{len(files)} done")
