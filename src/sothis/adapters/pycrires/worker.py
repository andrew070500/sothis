"""pycrires reduction of one CRIRES+ K/H/J night, run by ``sothis reduce``.

Andrea Barone's K/H/J pipeline (2026), built on Tomas Stolker's pycrires
(https://github.com/tomasstolker/pycrires), as resumable steps. It runs as a separate script so it can use whichever Python
environment has pycrires installed (``pycrires: python:`` in the config); from
SOTHIS it only loads the file ``extraction/planet_positions.py`` (numpy only).

    python worker.py --workdir <obs>/extr --outdir <obs> --date 2021-11-11 \
        --planets betapicb,betapicc --options '{"pwv": 1.0}'

Folders: pycrires works in ``--workdir`` (it needs ``raw/`` there and makes
``calib/``, ``config/``, ``product/``, ``header.csv``, ``files.json``).
``star.dat`` and the ``postavg_planet_spectrum_*`` files go to ``--outdir``.

Every step leaves a marker in ``<workdir>/.pycrires_state/``. Running again
skips finished steps, so an interrupted reduction resumes where it stopped.
``--force STEP`` redoes that step and everything after it.

Differences from pipeline_KHJ.py (numerics otherwise unchanged):
  * the planet and anti-planet output files had swapped names; now the
    spectrum from the planet rows is ``postavg_planet_spectrum_bgsub_nomodel_<i>.dat``
    and the one from the mirrored rows is ``..._anti_nomodel_<i>.dat``;
  * the anti-planet PSF was overwritten with the planet PSF
    (``anti_psf = np.clip(psf, ...)``); it now uses its own shifted PSF;
  * the three wavelength-correction passes are one step, so a resume never
    applies a pass twice to the same files;
  * whereistheplanet draws random orbit samples, so the planet separation (and
    so the spectra) changed slightly from run to run. The draw is now seeded
    and the separations used are saved in ``planet_separations.json``;
  * both nod positions are used (option ``nod: AB``); pipeline_KHJ.py used nod A
    only, half of the exposures;
  * the first wavelength pass runs its rows in parallel (wavelength_pass.py),
    with the same result as pycrires.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

DEFAULTS = {
    "nod": "AB",                  # AB = both nod positions, combined at the end; A or B = one of them
    "processes": 0,               # parallel processes of the first wavelength pass; 0 = SOTHIS_PROCESSES, else half of the cores
    "verbose": True,
    "extraction_1d": False,       # obs_nodding extraction_required
    "pwv": 1.0,                   # run_skycalc
    "max_separation": 2.0,        # custom_extract_2d, arcsec
    "wavecal_accuracy": [0.02, 0.005, 0.001],
    "starlight_window": 501,      # remove_starlight lp_window_length
    "telluric_mask": [0.6, 1.6],
    "svd_broadening_kernel": True,
    "n_modes": 5,                 # remove_systematics
    "restore_row_scale": True,    # undo pycrires' division of every row by its scatter, see systematics_removed
    "exclude_planet_rows": False, # pipeline_KHJ.py computed them but passed None
    "pixel_scale": 0.056,         # arcsec / pixel along the slit
    "chunk_size": 100,            # wavelength chunk for the empirical PSF
    "n_psf_rows": 5,              # central rows used for the stellar PSF
    "separations_mas": {},        # planet -> signed separation; skips the lookup
    "seed": 0,                    # whereistheplanet draws random orbit samples; fixed seed = same result every run
    "extraction": "planets",      # planets | all_rows | both
    "clean_calibs": False,        # pycrires clean_folder at the end (removes calib/ config/)
}


def say(msg: str) -> None:
    """Print a time-stamped progress line."""
    print(f"[pycrires {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# reduction steps (pycrires calls)

def _calibration_steps(o):
    """(name, function) pairs of the pycrires calibration recipes, in order."""
    v = o["verbose"]
    return [
        ("rename_files", lambda p: p.rename_files()),
        ("extract_header", lambda p: p.extract_header()),
        ("cal_dark", lambda p: p.cal_dark(verbose=v, create_sof=True)),
        ("calib_flat", lambda p: p.util_calib(calib_type="flat", verbose=v, create_sof=True)),
        ("trace", lambda p: p.util_trace(plot_trace=True, verbose=v, create_sof=True)),
        ("slit_curv", lambda p: _slit_curv(p, o)),
        ("extract_flat", lambda p: p.util_extract(calib_type="flat", verbose=v, create_sof=True)),
        ("normflat", lambda p: p.util_normflat(verbose=v, create_sof=True)),
        ("calib_une", lambda p: p.util_calib(calib_type="une", verbose=v, create_sof=True)),
        ("extract_une", lambda p: p.util_extract(calib_type="une", verbose=v, create_sof=True)),
        ("genlines", lambda p: p.util_genlines(verbose=v, create_sof=True)),
        ("wave_une_deg0", lambda p: p.util_wave(calib_type="une", poly_deg=0, wl_err=0.1, verbose=v, create_sof=True)),
        ("wave_une_deg2", lambda p: p.util_wave(calib_type="une", poly_deg=2, wl_err=0.03, verbose=v, create_sof=True)),
        ("calib_fpet", lambda p: p.util_calib(calib_type="fpet", verbose=v, create_sof=True)),
        ("extract_fpet", lambda p: p.util_extract(calib_type="fpet", verbose=v, create_sof=True)),
        ("wave_fpet", lambda p: p.util_wave(calib_type="fpet", poly_deg=4, wl_err=0.01, verbose=v, create_sof=True)),
    ]


def straight_slit_config(text: str) -> str:
    """The cr2res_util_slit_curv configuration with a straight (degree 1) slit."""
    return re.sub(r"(?m)^(cr2res\.cr2res_util_slit_curv\.degree)=.*$", r"\1=1", text)


def _slit_curv(p, o):
    """Slit tilt with a straight slit, whatever the version of the ESO pipeline.

    Newer versions of cr2res fit a curved slit by default (degree 2; older ones only know a
    straight one). pycrires custom_extract_2d turns the curved term into an extra shift along
    the detector that can be larger than correct_wavelengths_2d can repair.
    """
    config = Path(p.config_folder) / "util_slit_curv.rc"
    if not config.exists():
        p._create_config("cr2res_util_slit_curv", "util_slit_curv", o["verbose"])
    text = config.read_text(encoding="utf-8")
    if straight_slit_config(text) != text:
        say("slit_curv: fitting a straight slit (degree=1)")
        config.write_text(straight_slit_config(text), encoding="utf-8")
    p.util_slit_curv(plot_trace=False, verbose=o["verbose"], create_sof=True)


def _nodding(p, o):
    """Run obs_nodding; fall back to obs_nodding_irregular when the nodding sequence is irregular."""
    kw = dict(correct_bad_pixels=True, extraction_required=o["extraction_1d"],
              check_existing=False, verbose=o["verbose"], create_sof=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            p.obs_nodding(**kw)
    except UserWarning as exc:
        # Same rule as pipeline_KHJ.py: an irregular nodding sequence makes
        # obs_nodding warn, and obs_nodding_irregular handles it.
        say(f"obs_nodding warned ({exc}); using obs_nodding_irregular")
        p.obs_nodding_irregular(unique_pairs=False, **kw)


def nods(o) -> list[str]:
    """Nod positions to reduce, from the option ``nod`` (AB, A or B)."""
    chosen = str(o["nod"]).upper()
    if chosen not in ("A", "B", "AB"):
        raise SystemExit(f"nod must be AB, A or B, not {o['nod']!r}")
    return list(chosen)


def star_offsets(spec: np.ndarray) -> np.ndarray:
    """Position of the star from the middle of the slit [rows] per detector and order, as pycrires ``fit_gaussian`` measures it.

    ``spec``: flux (detector, order, rows, columns) of a custom_extract_2d file. NaN where the fit fails.
    """
    from scipy.optimize import curve_fit

    spec = np.nan_to_num(spec.astype(float), nan=0.0)
    n = spec.shape[2]
    x = np.arange(n) - (n - 1) / 2
    gauss = lambda x, amp, mean, sigma: amp * np.exp(-0.5 * (x - mean) ** 2 / sigma**2)  # noqa: E731
    offsets = np.full(spec.shape[:2], np.nan)
    for index in np.ndindex(offsets.shape):
        profile = np.median(spec[index], axis=1)
        guess = (profile.max(), x[np.argmax(spec[index].sum(axis=1))], 1.0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                offsets[index] = curve_fit(gauss, x, profile, p0=guess)[0][1]
        except RuntimeError:  # pycrires sets the flux of this order to NaN
            pass
    return offsets


def shift_errors(err: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """``err`` moved along the slit by ``-offsets`` rows, as pycrires moves the flux: the variance is interpolated linearly.

    Rows that come from outside the slit get the error of the nearest row.
    """
    out = err.astype(float)
    rows = np.arange(err.shape[2])
    for index in np.ndindex(offsets.shape):
        if not np.isfinite(offsets[index]):
            continue
        position = np.clip(rows + offsets[index], 0, len(rows) - 1)
        low = np.floor(position).astype(int)
        high, part = np.minimum(low + 1, len(rows) - 1), (position - low)[:, np.newaxis]
        variance = err[index].astype(float) ** 2
        out[index] = np.sqrt(np.where(part > 0, (1 - part) * variance[low] + part * variance[high], variance[low]))
    return out


def error_shift(product: Path, nod: str, exposure: int) -> np.ndarray | None:
    """Offsets by which the errors of one exposure still have to be moved, or None if they already follow the flux.

    pycrires 0.5.1 ``fit_gaussian`` moves the star to the middle of the slit in the flux but leaves the
    errors where they were. They are moved right after that step (``_fit_gaussian``). In nights reduced
    before, the errors of fit_gaussian are still those of custom_extract_2d.
    """
    from astropy.io import fits

    before = sorted((product / "custom_extract_2d").glob(f"cr2res_combined{nod}_*_extr2d.fits"))
    after = sorted((product / "fit_gaussian").glob(f"*_{nod}_*.fits"))
    if len(before) != len(after) or exposure >= len(after):
        say(f"WARNING nod {nod}, exposure {exposure}: no matching custom_extract_2d and fit_gaussian files; "
            "the errors are used as they are and may not follow the flux")
        return None
    err = fits.getdata(before[exposure], 2)
    if not np.array_equal(err, fits.getdata(after[exposure], "ERR"), equal_nan=True):
        return None
    return star_offsets(fits.getdata(before[exposure], 1))


def errors_with_flux(ctx, nod: str, exposure: int, err: np.ndarray) -> np.ndarray:
    """``err`` (detector, order, rows, columns) of one exposure, moved along the slit with the flux if the reduction did not do it."""
    shifts = ctx.setdefault("error_shift", {})
    if (nod, exposure) not in shifts:
        shifts[nod, exposure] = error_shift(ctx["product"], nod, exposure)
    offsets = shifts[nod, exposure]
    return err if offsets is None else shift_errors(err, offsets)


def _fit_gaussian(p, nod: str) -> None:
    """pycrires ``fit_gaussian``, and the errors moved along the slit with the flux."""
    from astropy.io import fits

    p.fit_gaussian(nod_ab=nod, extraction_input="custom_extract_2d")
    product = Path(p.product_folder)
    for i, f in enumerate(sorted((product / "fit_gaussian").glob(f"*_{nod}_*.fits"))):
        offsets = error_shift(product, nod, i)
        if offsets is not None:
            with fits.open(f, mode="update", memmap=False) as hdu:
                hdu["ERR"].data = shift_errors(hdu["ERR"].data, offsets)


def _processes(o) -> int:
    """Number of parallel processes for the first wavelength pass."""
    return int(o["processes"]) or int(os.environ.get("SOTHIS_PROCESSES", 0)) or max(1, (os.cpu_count() or 2) // 2)


def _wavecal(p, o, nod: str):
    """The three wavelength-correction passes as one step (first pass restarts from fit_gaussian)."""
    acc = list(o["wavecal_accuracy"])
    # Pass 1 starts again from fit_gaussian and rewrites every file, so the
    # later in-place passes never see a file that was already corrected.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from wavelength_pass import correct_rows
    correct_rows(p, nod, accuracy=acc[0], processes=_processes(o), say=say)
    for a in acc[1:]:
        p.correct_wavelengths_2d(nod_ab=nod, input_folder="correct_wavelengths_2d",
                                 collapse_spatially=True, collapse_exposures=True, accuracy=a)


def common_trace_orders(folder: Path) -> list[str]:
    """Keep only the orders found on all three detectors in the obs_nodding trace tables.

    pycrires 0.5.1 custom_extract_2d takes the number of orders from
    detector 1 and assumes every detector has as many; a partial edge order
    traced on one detector only (e.g. order 8 on detector 1) makes it fail
    with an IndexError. The original table is kept as ``*.orig.fits``.
    Returns messages about what was removed.
    """
    from astropy.io import fits

    messages = []
    for f in sorted(folder.glob("cr2res_obs_nodding_trace_wave_*.fits")):
        if f.name.endswith(".orig.fits"):
            continue
        with fits.open(f, memmap=False) as hdu:
            orders = [set(int(x) for x in hdu[d].data["Order"]) for d in (1, 2, 3)]
            common = set.intersection(*orders)
            if all(o == common for o in orders):
                continue
            backup = f.with_name(f.name[:-5] + ".orig.fits")
            if not backup.exists():
                hdu.writeto(backup)
            for d in (1, 2, 3):
                data = hdu[d].data
                keep = np.isin(data["Order"], sorted(common))
                hdu[d].data = data[keep]
                dropped = sorted(orders[d - 1] - common)
                if dropped:
                    messages.append(f"{f.name}: detector {d} order(s) {dropped} not on all detectors, left out")
            hdu.writeto(f, overwrite=True)
    for m in messages:
        say(f"WARNING {m}")
    return messages


def _nod_steps(o, ctx, nod: str):
    """(name, function) pairs that turn the obs_nodding images of one nod position into cleaned 2D spectra."""
    return [
        ("custom_extract_2d", lambda p: (common_trace_orders(Path("product") / "obs_nodding"),
                                         p.custom_extract_2d(nod_ab=nod, max_separation=float(o["max_separation"])))),
        ("fit_gaussian", lambda p: _fit_gaussian(p, nod)),
        ("correct_wavelengths_2d", lambda p: _wavecal(p, o, nod)),
        ("star_spectrum", lambda p: write_star(ctx, [nod])),
        ("remove_starlight", lambda p: p.remove_starlight(
            nod_ab=nod, input_folder="correct_wavelengths_2d",
            lp_window_length=int(o["starlight_window"]),
            telluric_mask=tuple(o["telluric_mask"]),
            svd_broadening_kernel=bool(o["svd_broadening_kernel"]))),
        ("remove_systematics", lambda p: p.remove_systematics(
            nod_ab=nod, n_modes=int(o["n_modes"]), input_folder="remove_starlight",
            normalize=True, exclude_rows=planet_rows(ctx, nod) if o["exclude_planet_rows"] else None)),
    ]


def build_steps(o, ctx):
    """All resumable steps of the night, as (name, function of the Pipeline) pairs.

    The steps of the second nod position come after those of the first, so a night that was
    reduced with one nod keeps its finished steps.
    """
    first, *others = nods(o)
    steps = list(_calibration_steps(o))
    steps += [
        ("obs_nodding", lambda p: _nodding(p, o)),
        ("run_skycalc", lambda p: p.run_skycalc(pwv=float(o["pwv"]))),
        ("plot_spectra", lambda p: p.plot_spectra(nod_ab=first, telluric=True, corrected=False, file_id=0)),
    ]
    steps += _nod_steps(o, ctx, first)
    for nod in others:
        # the star spectrum of the second nod alone is not needed: both are combined at the end
        steps += [(f"{name}_nod_{nod}", f) for name, f in _nod_steps(o, ctx, nod) if name != "star_spectrum"]
    if others:
        steps.append(("star_spectrum_combined", lambda p: write_star(ctx)))
    steps += [
        ("planet_spectra", lambda p: write_planets(ctx)),
        ("all_rows_spectra", lambda p: write_all_rows(ctx)),
    ]
    return steps


def nod_changed(state: Path, o) -> None:
    """Remove the markers that no longer hold when the option ``nod`` differs from the last run of this night.

    The final files are always written again. The 2D steps are kept, unless the first nod
    position is another one. Nights without a record were reduced with nod A.
    """
    record, now = state / "nod", "".join(nods(o))
    before = record.read_text().strip() if record.exists() else "A"
    if before != now:
        final = ("star_spectrum", "star_spectrum_combined", "planet_spectra", "all_rows_spectra")
        two_d = tuple(name for name, _ in _nod_steps(o, {}, "A"))
        for f in state.glob("*.done"):
            name = f.stem.split("_", 1)[1]
            if name in final or (before[0] != now[0] and name.split("_nod_")[0] in two_d):
                f.unlink()
    record.write_text(now + "\n")


def enabled(name: str, o) -> bool:
    """The two extraction steps run only when chosen with ``extraction``."""
    ext = o["extraction"]
    if name == "planet_spectra":
        return ext in ("planets", "both")
    if name == "all_rows_spectra":
        return ext in ("all_rows", "both")
    return True


# ----------------------------------------------------------------------------
# planet positions

PLANET_POSITIONS = Path(__file__).resolve().parents[2] / "extraction" / "planet_positions.py"


def positions_module():
    """``planet_positions.py`` of the L/M extraction (loaded by path: this worker may run in another Python)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("planet_positions", PLANET_POSITIONS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def known_separation(planet: str, day: str) -> float | None:
    """Signed separation [mas] of a planet whereistheplanet does not know (beta Pic d), as in the L/M extraction; else None."""
    return positions_module().signed_separation(planet, day)


def separations_px(ctx) -> list[float]:
    """Planet separations along the slit [px]; saved to planet_separations.json.

    From the config, else planet_positions.py, else whereistheplanet (seeded).
    Negative = on the other side of the star from beta Pic b.
    """
    if "sep_px" in ctx:
        return ctx["sep_px"]
    o = ctx["o"]
    given = {k.lower(): float(v) for k, v in (o.get("separations_mas") or {}).items()}
    seps_mas = []
    predict = None
    for planet in ctx["planets"]:
        if planet.lower() in given:
            seps_mas.append(given[planet.lower()])
            say(f"{planet}: separation {seps_mas[-1]:.2f} mas (from config)")
            continue
        known = known_separation(planet, ctx["date"])
        if known is not None:
            seps_mas.append(known)
            say(f"{planet}: separation {known:.2f} mas on {ctx['date']} (planet_positions.py)")
            continue
        if predict is None:
            if ctx["wip"]:
                sys.path.insert(0, str(ctx["wip"]))
            from astropy.time import Time
            from whereistheplanet.whereistheplanet import predict_planet
            predict = lambda name: predict_planet(name, Time(ctx["date"]))  # noqa: E731
        np.random.seed(int(o["seed"]) if o["seed"] is not None else None)
        params = predict(planet)
        seps_mas.append(positions_module().with_side(planet, float(params[2][0]), float(params[3][0])))
        say(f"{planet}: separation {seps_mas[-1]:.2f} mas on {ctx['date']} (whereistheplanet)")
    ctx["sep_px"] = [s / 1000.0 / float(o["pixel_scale"]) for s in seps_mas]
    record = ctx["outdir"] / "planet_separations.json"
    record.write_text(json.dumps({"date": ctx["date"], "pixel_scale": o["pixel_scale"],
                                  "separation_mas": dict(zip(ctx["planets"], seps_mas)),
                                  "separation_px": dict(zip(ctx["planets"], ctx["sep_px"]))}, indent=2))
    return ctx["sep_px"]


def planet_rows(ctx, nod: str) -> list[int]:
    """Rows around each planet, as pipeline_KHJ.py computed them for exclude_rows."""
    from astropy.io import fits

    first = sorted((ctx["product"] / "remove_starlight").glob(f"*_{nod}_*.fits"))[0]
    total_rows = fits.getdata(first, "SPEC").shape[2]
    rows = []
    for sep in separations_px(ctx):
        row = np.round((total_rows - 1) / 2 - sep)
        rows += [int(r) for r in np.arange(row - 2, row + 3, 1, dtype=int)]
    return rows


# ----------------------------------------------------------------------------
# stellar PSF and spectrum (pipeline_KHJ.py "STELLAR SPECTRA EXTRACTION")

def _fits_files(folder: Path, nod: str) -> list[Path]:
    """Nod-``nod`` FITS files of ``folder``; exits if there are none."""
    files = sorted(folder.glob(f"*_{nod}_*.fits"))
    if not files:
        raise SystemExit(f"No nod-{nod} FITS files in {folder}")
    return files


def stellar_model(ctx, nod: str) -> dict:
    """Weighted-mean stellar spectrum of the central rows of one nod position and its empirical PSF per chunk."""
    if nod in ctx.setdefault("star", {}):
        return ctx["star"][nod]
    from astropy.io import fits
    from scipy.interpolate import make_interp_spline

    o = ctx["o"]
    n_rows = int(o["n_psf_rows"])
    half = n_rows // 2
    chunk = int(o["chunk_size"])
    files = _fits_files(ctx["product"] / "correct_wavelengths_2d", nod)
    say(f"nod {nod}: stellar spectrum from {len(files)} files")
    all_spec, all_err, ref_wave = [], [], None
    for i, f in enumerate(files):
        with fits.open(f, memmap=False) as hdu:
            total_rows = hdu["SPEC"].data.shape[2]
            c = int(np.round((total_rows - 1) / 2))
            central = list(range(c - half, c + half + 1))
            all_spec.append(hdu["SPEC"].data[:, :, central, :])  # det, order, rows, columns
            all_err.append(errors_with_flux(ctx, nod, i, hdu["ERR"].data)[:, :, central, :])
            if i == 0:
                ref_wave = hdu["WAVE"].data[:, :, central, :]  # the same in every file
    all_spec, all_err = np.array(all_spec), np.array(all_err)
    weights = 1.0 / all_err**2
    spec = np.sum(all_spec * weights, axis=0) / np.sum(weights, axis=0)
    err = np.sqrt(1.0 / np.sum(weights, axis=0))
    # rows x (det, order, column), sorted by wavelength
    spec = spec.transpose(2, 0, 1, 3).reshape(n_rows, -1)
    err = err.transpose(2, 0, 1, 3).reshape(n_rows, -1)
    ref_wave = ref_wave.transpose(2, 0, 1, 3).reshape(n_rows, -1)
    order = np.argsort(ref_wave[0, :])
    spec, err, ref_wave = spec[:, order], err[:, order], ref_wave[:, order]

    rows = np.arange(n_rows)
    centre = spec[half, :]
    n_pix = spec.shape[1]
    psfs = []
    star = np.zeros(n_pix)
    star_err = np.zeros(n_pix)
    for start in range(0, n_pix, chunk):
        sl = slice(start, start + chunk)
        collapsed = np.nansum(spec[:, sl] / centre[sl], axis=1)
        spline = make_interp_spline(rows, collapsed)
        psf = np.clip(spline(rows), 0, None)
        psf /= psf.sum()
        psfs.append(spline)
        star[sl] = psf @ spec[:, sl]
        star_err[sl] = np.sqrt((psf**2) @ (err[:, sl] ** 2))
    ctx["star"][nod] = dict(wave=ref_wave[0, :], spec=star, err=star_err, psfs=psfs,
                            order=order, rows=rows, half=half, chunk=chunk,
                            piece=order // all_spec.shape[-1])  # detector and order of every pixel
    return ctx["star"][nod]


# ----------------------------------------------------------------------------
# combining the nod positions

def on_wavelengths_of(target: dict, source: dict, values: np.ndarray) -> np.ndarray:
    """``values`` (..., pixels) of the ``source`` nod, interpolated to the wavelengths of the ``target`` nod.

    Every detector and order of the target takes the piece of the source that overlaps
    most with it. Pixels outside that piece are NaN.
    """
    out = np.full(values.shape[:-1] + (len(target["wave"]),), np.nan)
    limits = {p: (w.min(), w.max()) for p in np.unique(source["piece"])
              for w in [source["wave"][source["piece"] == p]]}
    flat, result = values.reshape(-1, values.shape[-1]), out.reshape(-1, out.shape[-1])
    for piece in np.unique(target["piece"]):
        here = np.flatnonzero(target["piece"] == piece)
        w = target["wave"][here]
        overlap = {p: min(hi, w.max()) - max(lo, w.min()) for p, (lo, hi) in limits.items()}
        best = max(overlap, key=overlap.get)
        if overlap[best] <= 0:
            continue
        there = np.flatnonzero(source["piece"] == best)
        x = source["wave"][there]
        right = np.clip(np.searchsorted(x, w), 1, len(x) - 1)
        f = (w - x[right - 1]) / (x[right] - x[right - 1])
        inside = (w >= x[0]) & (w <= x[-1])
        a, b = flat[:, there[right - 1]], flat[:, there[right]]
        result[:, here] = np.where(inside, a * (1 - f) + b * f, np.nan)
    return out


def combine(parts: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted mean (weights 1/error^2) of (flux, error, scatter error) of the nod positions, on one wavelength grid.

    With one nod its values are returned unchanged. A pixel that one nod does not have
    comes from the other alone. The scatter error is propagated with the same weights.
    """
    if len(parts) == 1:
        return parts[0]
    flux, err, err2 = (np.array([p[i] for p in parts], float) for i in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        good = np.isfinite(flux) & np.isfinite(err) & (err != 0)
        w = np.where(good, 1.0 / np.where(good, err, 1.0) ** 2, 0.0)
        total = w.sum(axis=0)
        mean = (w * np.where(good, flux, 0.0)).sum(axis=0) / total
        scatter = np.sqrt((w**2 * np.where(good, err2, 0.0) ** 2).sum(axis=0)) / total
        error = np.where(total > 0, np.sqrt(1.0 / total), np.nan)
    return mean, error, np.where(total > 0, scatter, np.nan)


def write_star(ctx, use: list[str] | None = None) -> None:
    """Write the stellar spectrum to ``<outdir>/star.dat`` (wavelength, flux, error).

    With two nod positions it is their weighted mean on the wavelengths of the first, after
    scaling the second to the flux level of the first.
    """
    import pandas as pd

    models = [stellar_model(ctx, nod) for nod in (use or nods(ctx["o"]))]
    s = dict(models[0])
    if len(models) > 1:
        parts = [(s["spec"], s["err"], s["err"])]
        for m in models[1:]:
            flux, err = on_wavelengths_of(s, m, np.array([m["spec"], m["err"]]))
            with np.errstate(divide="ignore", invalid="ignore"):
                level = np.nanmedian(s["spec"] / flux)
            parts.append((flux * level, err * level, err * level))
        s["spec"], s["err"], _ = combine(parts)
    out = ctx["outdir"] / "star.dat"
    pd.DataFrame(np.column_stack((s["wave"], s["spec"], s["err"]))).to_csv(
        out, index=False, header=False, sep=" ")
    say(f"wrote {out}")


# ----------------------------------------------------------------------------
# planet and anti-planet spectra (pipeline_KHJ.py "MERGE AND FORMAT")

def _flags(x: np.ndarray, window: int = 499, limit: float = 0.1) -> np.ndarray:
    """1 where |x - median| / median <= limit, the median taken over blocks of ``window``."""
    madv = np.zeros(x.shape[0])
    for lo in range(0, x.shape[0], window):
        med = np.median(x[lo:lo + window])
        madv[lo:lo + window] = np.abs(x[lo:lo + window] - med) / med
    return (madv <= limit).astype(int)


def _save(path: Path, wave, spec, err, err2) -> None:
    """Write one spectrum file (wavelength, flux, |error|, quality flag, |error2|) without NaN rows."""
    import pandas as pd

    mask = ~np.isnan(spec)
    spec, err, err2, wave = spec[mask], np.abs(err[mask]), np.abs(err2[mask]), wave[mask]
    df = pd.DataFrame(np.column_stack((wave, spec, err, _flags(spec), err2))).dropna()
    df.to_csv(path, index=False, header=False, sep=" ")
    say(f"wrote {path}")


def systematics_removed(ctx, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """SPEC and ERR (det, order, rows, columns) of one remove_systematics file, in the units of the star.

    pycrires remove_systematics(normalize=True) divides every row of every order by its scatter and does not
    multiply it back, so the spectra it writes have no common flux scale: planet/star came out too small and
    differed from night to night. The scatter is computed again here from the remove_starlight file, the same way pycrires does it, and multiplied back (option ``restore_row_scale``).
    The errors are moved along the slit with the flux if the reduction did not do it (``error_shift``).
    """
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdu:
        spec, err = hdu["SPEC"].data.astype(float), hdu["ERR"].data.astype(float)
    nod, exposure = re.search(r"_nod_([AB])_(\d+)", Path(path).name).groups()
    restore = ctx["o"].get("restore_row_scale", True)
    if not restore and errors_with_flux(ctx, nod, int(exposure), err) is err:
        return spec, err  # nothing to do
    from pycrires import util

    before = fits.getdata(ctx["product"] / "remove_starlight" / Path(path).name, "SPEC").astype(float)
    if before.shape != spec.shape:
        raise SystemExit(f"{path}: remove_starlight and remove_systematics files do not belong together")
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # empty rows
        scale = np.empty(spec.shape[:3] + (1,))
        for d in range(spec.shape[0]):
            for order in range(spec.shape[1]):
                scatter = np.nanstd(util.flag_outliers(before[d, order], sigma=3.0), axis=1)[:, np.newaxis]
                scale[d, order] = scatter
        err = errors_with_flux(ctx, nod, int(exposure), err * scale)  # in the units of the star
    return (spec * scale, err) if restore else (spec, err / scale)


def planet_spectra(ctx, nod: str) -> dict[tuple[int, str], tuple]:
    """Planet and anti-planet spectra of one nod position, divided by its star.

    Returns (flux, error, scatter between the exposures) for every (planet index, "" or "anti_").
    """
    s = stellar_model(ctx, nod)
    seps = separations_px(ctx)
    files = _fits_files(ctx["product"] / "remove_systematics", nod)
    say(f"nod {nod}: planet spectra from {len(files)} files, separations {np.round(seps, 2).tolist()} px")
    n_pix, n_pl, chunk, rows = len(s["wave"]), len(seps), s["chunk"], s["rows"]
    half = s["half"]
    shape = (len(files), n_pix, n_pl)
    pl_spec, pl_err = np.zeros(shape), np.zeros(shape)
    an_spec, an_err = np.zeros(shape), np.zeros(shape)
    for j, f in enumerate(files):
        spec, err = systematics_removed(ctx, f)
        total_rows = spec.shape[2]
        spec = spec.transpose(2, 0, 1, 3).reshape(total_rows, -1)[:, s["order"]]
        err = err.transpose(2, 0, 1, 3).reshape(total_rows, -1)[:, s["order"]]
        for k, sep in enumerate(seps):
            pl_row = (total_rows - 1) / 2 - sep
            pl_rows = np.arange(np.round(pl_row) - half, np.round(pl_row) + half + 1, 1, dtype=int)
            an_rows = np.arange(np.round(pl_row + 2 * sep) - half,
                                np.round(pl_row + 2 * sep) + half + 1, 1, dtype=int)
            for r in (pl_rows, an_rows):
                if r.min() < 0 or r.max() >= total_rows:
                    raise SystemExit(f"{ctx['planets'][k]}: rows {r.tolist()} outside the "
                                     f"{total_rows} extracted rows; raise max_separation")
            delta = pl_row - np.round(pl_row)
            for i, start in enumerate(range(0, n_pix, chunk)):
                sl = slice(start, start + chunk)
                psf = np.clip(s["psfs"][i](rows - delta), 0, None)  # PSF at the planet's sub-pixel position
                psf /= psf.sum()
                anti_psf = np.clip(s["psfs"][i](rows + delta), 0, None)  # mirrored position
                anti_psf /= anti_psf.sum()
                pl_spec[j, sl, k] = psf @ spec[pl_rows, sl]
                pl_err[j, sl, k] = np.sqrt((psf**2) @ (err[pl_rows, sl] ** 2))
                an_spec[j, sl, k] = anti_psf @ spec[an_rows, sl]
                an_err[j, sl, k] = np.sqrt((anti_psf**2) @ (err[an_rows, sl] ** 2))

    n_rows = 2 * half + 1
    out = {}
    for k in range(n_pl):
        for prefix, fs, es in (("", pl_spec, pl_err), ("anti_", an_spec, an_err)):
            w = 1.0 / (es[:, :, k] ** 2)
            mean = np.sum(fs[:, :, k] * w, axis=0) / np.sum(w, axis=0)
            err = np.sqrt(1.0 / np.sum(w, axis=0))
            # as in pipeline_KHJ.py: scatter over exposures / sqrt(number of rows)
            err2 = np.std(fs[:, :, k], axis=0) / np.sqrt(n_rows)
            out[k, prefix] = (mean / s["spec"], err / s["spec"], err2 / s["spec"])
    return out


def write_planets(ctx) -> None:
    """Write the planet and anti-planet spectra, all nod positions combined (``postavg_planet_spectrum_bgsub[_anti]_nomodel_<i>.dat``)."""
    first, *others = nods(ctx["o"])
    s = stellar_model(ctx, first)
    spectra = planet_spectra(ctx, first)
    more = [(stellar_model(ctx, nod), planet_spectra(ctx, nod)) for nod in others]
    for (k, prefix), own in spectra.items():
        parts = [own] + [tuple(on_wavelengths_of(s, m, np.array(x[k, prefix]))) for m, x in more]
        _save(ctx["outdir"] / f"postavg_planet_spectrum_bgsub_{prefix}nomodel_{k}.dat", s["wave"], *combine(parts))


# ----------------------------------------------------------------------------
# every-row extraction (blind search / detection maps)

ALL_ROWS_FILE = "postavg_spectra_all_rows_bgsub_nomodel.dat"


def row_spectra(ctx, nod: str) -> tuple[np.ndarray, tuple]:
    """One optimal extraction per slit row of one nod position, divided by its star.

    Returns the offsets of the rows from the star and (flux, error, scatter between the exposures), each (rows, pixels).
    """
    from astropy.io import fits

    s = stellar_model(ctx, nod)
    files = _fits_files(ctx["product"] / "remove_systematics", nod)
    n_pix, chunk, rows, half = len(s["wave"]), s["chunk"], s["rows"], s["half"]
    with fits.open(files[0], memmap=False) as hdu:
        total_rows = hdu["SPEC"].data.shape[2]
    centre = (total_rows - 1) / 2
    row_ids = np.arange(half, total_rows - half)  # rows whose 5-row window fits in the slit
    say(f"nod {nod}: all-rows extraction: {len(row_ids)} rows x {len(files)} files")
    # A PSF centred on a pixel row: the same spline per chunk as for the star.
    psfs = []
    for i in range(0, n_pix, chunk):
        psf = np.clip(s["psfs"][i // chunk](rows), 0, None)
        psfs.append(psf / psf.sum())
    fsum = np.zeros((len(row_ids), n_pix))
    wsum = np.zeros((len(row_ids), n_pix))
    exposures = np.zeros((len(files), len(row_ids), n_pix), dtype=np.float32)
    for j, f in enumerate(files):
        spec, err = systematics_removed(ctx, f)
        spec = spec.transpose(2, 0, 1, 3).reshape(total_rows, -1)[:, s["order"]]
        err = err.transpose(2, 0, 1, 3).reshape(total_rows, -1)[:, s["order"]]
        for i, start in enumerate(range(0, n_pix, chunk)):
            sl = slice(start, start + chunk)
            psf = psfs[i]
            # windows[k] = rows row_ids[k]-half .. row_ids[k]+half
            win_s = np.stack([spec[row_ids + d, sl] for d in range(-half, half + 1)], axis=1)
            win_e = np.stack([err[row_ids + d, sl] for d in range(-half, half + 1)], axis=1)
            fx = np.einsum("r,krp->kp", psf, win_s)
            ex = np.sqrt(np.einsum("r,krp->kp", psf**2, win_e**2))
            w = 1.0 / ex**2
            # weighted mean over exposures, accumulated (same formula as the planet spectra)
            fsum[:, sl] += fx * w
            wsum[:, sl] += w
            exposures[j, :, sl] = fx
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = fsum / wsum / s["spec"]
        err = np.where(wsum > 0, np.sqrt(1.0 / wsum), np.nan) / np.abs(s["spec"])
        err2 = np.std(exposures, axis=0, dtype=float) / np.sqrt(2 * half + 1) / np.abs(s["spec"])  # as for the planets
    return centre - row_ids, (mean, err, err2)


def write_all_rows(ctx) -> None:
    """One optimal extraction per slit row, same method as the planet extraction.

    Output, in the format PSF_subtraction_all_rows.py writes for L/M data: one
    file, columns wave, flux/star, error/star, wok, rho_px, scatter/star (scatter
    between the exposures, the same "additional error" as in the planet files). rho_px is the signed
    offset of the row from the star, with the same sign as the planet
    separations (planet i sits at rho = +separation). The anti-spectrum of row
    +rho is the row at -rho, so wok is computed from that mirror row (0 when the
    mirror row is missing). Bins without data stay NaN, so every row has the
    same wavelength grid.
    """
    import pandas as pd

    first, *others = nods(ctx["o"])
    s = stellar_model(ctx, first)
    n_pix = len(s["wave"])
    rho, own = row_spectra(ctx, first)
    parts = [own]
    for nod in others:
        other_rho, x = row_spectra(ctx, nod)
        if not np.array_equal(rho, other_rho):
            raise SystemExit(f"nod {first} and nod {nod} have different slit rows")
        parts.append(tuple(on_wavelengths_of(s, stellar_model(ctx, nod), np.array(x))))
    mean, err, err2 = combine(parts)
    index = {float(r): k for k, r in enumerate(rho)}
    blocks = []
    for k, r in enumerate(rho):
        wok = np.zeros(n_pix)
        m = index.get(float(-r))
        if m is not None:
            ok = ~np.isnan(mean[m])
            wok[ok] = _flags(mean[m][ok])
        blocks.append(np.column_stack((s["wave"], mean[k], err[k], wok, np.full(n_pix, r), err2[k])))
    out = ctx["outdir"] / ALL_ROWS_FILE
    pd.DataFrame(np.vstack(blocks)).to_csv(out, index=False, header=False, sep=" ", na_rep="nan")
    say(f"wrote {out} ({len(rho)} rows, rho {rho.min():+g} .. {rho.max():+g} px)")


# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    """Command-line entry: run (or resume) all steps for one night. Returns the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True, type=Path, help="pycrires folder (holds raw/)")
    ap.add_argument("--outdir", required=True, type=Path, help="where star.dat and postavg_*.dat go")
    ap.add_argument("--date", required=True, help="night (YYYY-MM-DD) for the planet positions")
    ap.add_argument("--planets", default="betapicb,betapicc", help="whereistheplanet names, comma separated")
    ap.add_argument("--options", default="{}", help="JSON with values that override DEFAULTS")
    ap.add_argument("--wip", type=Path, default=None, help="folder that contains the whereistheplanet package")
    ap.add_argument("--force", default=None, metavar="STEP", help="redo this step and every later one")
    ap.add_argument("--list", action="store_true", help="list the steps and which are done")
    a = ap.parse_args(argv)

    o = {**DEFAULTS, **json.loads(a.options)}
    unknown = set(o) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"Unknown pycrires options: {sorted(unknown)}. Known: {sorted(DEFAULTS)}")
    workdir, outdir = a.workdir.resolve(), a.outdir.resolve()
    state = workdir / ".pycrires_state"
    state.mkdir(parents=True, exist_ok=True)
    ctx = dict(o=o, product=workdir / "product", outdir=outdir, date=a.date,
               planets=[p for p in a.planets.split(",") if p], wip=a.wip)
    steps = build_steps(o, ctx)
    names = [n for n, _ in steps]
    marker = {n: state / f"{i:02d}_{n}.done" for i, (n, _) in enumerate(steps)}

    if a.list:
        for n in names:
            print(f"  [{'x' if marker[n].exists() else ' '}] {n}")
        return 0
    if a.force:
        if a.force not in names:
            raise SystemExit(f"--force: unknown step {a.force}. Steps: {', '.join(names)}")
        for n in names[names.index(a.force):]:
            marker[n].unlink(missing_ok=True)

    if o["extraction"] not in ("planets", "all_rows", "both"):
        raise SystemExit(f"extraction must be planets, all_rows or both, not {o['extraction']!r}")
    steps = [(n, f) for n, f in steps if enabled(n, o)]
    names = [n for n, _ in steps]
    nod_changed(state, o)
    todo = [(n, f) for n, f in steps if not marker[n].exists()]
    (state / "total").write_text(f"{len(names)}\n")  # read by `sothis status`
    if not todo:
        say("all steps already done (use --force STEP to redo one)")
        return 0
    say(f"{len(names) - len(todo)} of {len(names)} steps done; next: {todo[0][0]}")

    os.chdir(workdir)
    import pycrires

    pipe = pycrires.Pipeline(str(workdir))
    for n, f in todo:
        say(f"step {names.index(n) + 1}/{len(names)}: {n}")
        t0 = time.time()
        f(pipe)
        marker[n].write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        say(f"done {n} in {time.time() - t0:.0f} s")
    if o["clean_calibs"]:
        pipe.clean_folder(keep_product=True)
    say("reduction finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
