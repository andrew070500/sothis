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
    and the separations used are saved in ``planet_separations.json``.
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
    "nod": "A",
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


def _wavecal(p, o):
    """The three wavelength-correction passes as one step (first pass restarts from fit_gaussian)."""
    nod = o["nod"]
    acc = list(o["wavecal_accuracy"])
    # Pass 1 starts again from fit_gaussian and rewrites every file, so the
    # later in-place passes never see a file that was already corrected.
    p.correct_wavelengths_2d(nod_ab=nod, input_folder="fit_gaussian", collapse_spatially=False,
                             collapse_exposures=False, create_plots=True, accuracy=acc[0])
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


def build_steps(o, ctx):
    """All resumable steps of the night, as (name, function of the Pipeline) pairs."""
    nod = o["nod"]
    steps = list(_calibration_steps(o))
    steps += [
        ("obs_nodding", lambda p: _nodding(p, o)),
        ("run_skycalc", lambda p: p.run_skycalc(pwv=float(o["pwv"]))),
        ("plot_spectra", lambda p: p.plot_spectra(nod_ab=nod, telluric=True, corrected=False, file_id=0)),
        ("custom_extract_2d", lambda p: (common_trace_orders(Path("product") / "obs_nodding"),
                                         p.custom_extract_2d(nod_ab=nod, max_separation=float(o["max_separation"])))),
        ("fit_gaussian", lambda p: p.fit_gaussian(nod_ab=nod, extraction_input="custom_extract_2d")),
        ("correct_wavelengths_2d", lambda p: _wavecal(p, o)),
        ("star_spectrum", lambda p: write_star(ctx)),
        ("remove_starlight", lambda p: p.remove_starlight(
            nod_ab=nod, input_folder="correct_wavelengths_2d",
            lp_window_length=int(o["starlight_window"]),
            telluric_mask=tuple(o["telluric_mask"]),
            svd_broadening_kernel=bool(o["svd_broadening_kernel"]))),
        ("remove_systematics", lambda p: p.remove_systematics(
            nod_ab=nod, n_modes=int(o["n_modes"]), input_folder="remove_starlight",
            normalize=True, exclude_rows=planet_rows(ctx) if o["exclude_planet_rows"] else None)),
        ("planet_spectra", lambda p: write_planets(ctx)),
        ("all_rows_spectra", lambda p: write_all_rows(ctx)),
    ]
    return steps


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


def planet_rows(ctx) -> list[int]:
    """Rows around each planet, as pipeline_KHJ.py computed them for exclude_rows."""
    from astropy.io import fits

    first = sorted((ctx["product"] / "remove_starlight").glob(f"*_{ctx['o']['nod']}_*.fits"))[0]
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


def stellar_model(ctx) -> dict:
    """Weighted-mean stellar spectrum of the central rows and its empirical PSF per chunk."""
    if "star" in ctx:
        return ctx["star"]
    from astropy.io import fits
    from scipy.interpolate import make_interp_spline

    o = ctx["o"]
    n_rows = int(o["n_psf_rows"])
    half = n_rows // 2
    chunk = int(o["chunk_size"])
    files = _fits_files(ctx["product"] / "correct_wavelengths_2d", o["nod"])
    say(f"stellar spectrum from {len(files)} files")
    all_spec, all_err, ref_wave = [], [], None
    for i, f in enumerate(files):
        with fits.open(f, memmap=False) as hdu:
            total_rows = hdu["SPEC"].data.shape[2]
            c = int(np.round((total_rows - 1) / 2))
            central = list(range(c - half, c + half + 1))
            all_spec.append(hdu["SPEC"].data[:, :, central, :])  # det, order, rows, columns
            all_err.append(hdu["ERR"].data[:, :, central, :])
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
    ctx["star"] = dict(wave=ref_wave[0, :], spec=star, err=star_err, psfs=psfs,
                       order=order, rows=rows, half=half, chunk=chunk)
    return ctx["star"]


def write_star(ctx) -> None:
    """Write the stellar spectrum to ``<outdir>/star.dat`` (wavelength, flux, error)."""
    import pandas as pd

    s = stellar_model(ctx)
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
    """
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdu:
        spec, err = hdu["SPEC"].data.astype(float), hdu["ERR"].data.astype(float)
    if not ctx["o"].get("restore_row_scale", True):
        return spec, err
    from pycrires import util

    before = fits.getdata(ctx["product"] / "remove_starlight" / Path(path).name, "SPEC").astype(float)
    if before.shape != spec.shape:
        raise SystemExit(f"{path}: remove_starlight and remove_systematics files do not belong together")
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # empty rows
        for d in range(spec.shape[0]):
            for order in range(spec.shape[1]):
                scatter = np.nanstd(util.flag_outliers(before[d, order], sigma=3.0), axis=1)[:, np.newaxis]
                spec[d, order] *= scatter
                err[d, order] *= scatter
    return spec, err


def write_planets(ctx) -> None:
    """Extract and write the planet and anti-planet spectra (``postavg_planet_spectrum_bgsub[_anti]_nomodel_<i>.dat``) and/or the all-rows file."""
    o = ctx["o"]
    s = stellar_model(ctx)
    seps = separations_px(ctx)
    files = _fits_files(ctx["product"] / "remove_systematics", o["nod"])
    say(f"planet spectra from {len(files)} files, separations {np.round(seps, 2).tolist()} px")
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
    for k in range(n_pl):
        for prefix, fs, es in (("", pl_spec, pl_err), ("anti_", an_spec, an_err)):
            w = 1.0 / (es[:, :, k] ** 2)
            mean = np.sum(fs[:, :, k] * w, axis=0) / np.sum(w, axis=0)
            err = np.sqrt(1.0 / np.sum(w, axis=0))
            # as in pipeline_KHJ.py: scatter over exposures / sqrt(number of rows)
            err2 = np.std(fs[:, :, k], axis=0) / np.sqrt(n_rows)
            _save(ctx["outdir"] / f"postavg_planet_spectrum_bgsub_{prefix}nomodel_{k}.dat",
                  s["wave"], mean / s["spec"], err / s["spec"], err2 / s["spec"])


# ----------------------------------------------------------------------------
# every-row extraction (blind search / detection maps)

ALL_ROWS_FILE = "postavg_spectra_all_rows_bgsub_nomodel.dat"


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
    from astropy.io import fits
    import pandas as pd

    o = ctx["o"]
    s = stellar_model(ctx)
    files = _fits_files(ctx["product"] / "remove_systematics", o["nod"])
    n_pix, chunk, rows, half = len(s["wave"]), s["chunk"], s["rows"], s["half"]
    with fits.open(files[0], memmap=False) as hdu:
        total_rows = hdu["SPEC"].data.shape[2]
    centre = (total_rows - 1) / 2
    row_ids = np.arange(half, total_rows - half)  # rows whose 5-row window fits in the slit
    say(f"all-rows extraction: {len(row_ids)} rows x {len(files)} files")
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
    rho = centre - row_ids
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
