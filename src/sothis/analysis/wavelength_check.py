"""Check, and correct, the wavelengths of L and M nights with the Earth's lines in the star's spectrum.

The planet spectra get their wavelengths from the cr2res trace-wave tables. molecfit fits
better ones on the star, but they are not used in the extraction, so a few
orders (or all of them) can be off by much more than a line width, and the planet's signal is lost.

Here every piece of the star's spectrum (one detector and order) is compared with the
telluric model molecfit fitted that night (``BEST_FIT_MODEL_STAR.fits``). A piece that is
off by more than ``MIN_SHIFT`` km/s gets a correction ``v(x) = a + b x + c x^2``, with x from
-1 to 1 along the detector and true wavelength = wavelength * (1 + v / c). Pieces with too
few telluric lines can't be checked; they are corrected only when most of the night is off,
with the smooth trend of the other pieces.

The correction is applied at the end of the preprocess step, after the star's lines are
subtracted, so star and planet are always on the same wavelengths there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

C_KMS = 299792.458
MIN_SHIFT = 6.0  # km/s; smaller differences are normal and are left alone
MIN_MATCH = 0.75  # correlation with the telluric model needed after the correction
MIN_GAIN = 0.03  # ... and how much better than before
CURVE_GAIN = 0.02  # better match needed to use the curved term c
MAX_CHANGE = 100.0  # km/s along one piece; more is a wrong fit
MOST = 0.6  # above this fraction of wrong pieces the whole night is taken as wrong
SMOOTH_PIXELS = 301
STAR = "cr2res_obs_nodding_extracted_combined.fits"
MODEL = "BEST_FIT_MODEL_STAR.fits"
CACHE = "wavelength_check.json"
SKY_MODEL = Path("calib") / "run_skycalc" / "transm_spec.dat"  # pycrires nights
PARTS = 3  # each piece of a pycrires star is checked in this many parts
MIN_LINES = 0.02  # scatter of the model's lines needed to check a part
MIN_PARTS = 2  # shifted parts needed for a warning: a single one can be a badly extracted stretch
STAR_LIMIT = 150.0  # km/s; largest shift looked for
WEAK_MATCH = (0.65, 0.4)  # a part with a weaker match counts too if a shift improves it this much


def _lines(flux: np.ndarray) -> np.ndarray:
    """Spectrum divided by its smooth part, minus 1."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(flux / uniform_filter1d(flux, SMOOTH_PIXELS) - 1, posinf=0, neginf=0)


def _velocity(x: np.ndarray, coef) -> np.ndarray:
    return coef[0] + coef[1] * x + coef[2] * x * x


def _x(wave: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return 2 * (wave - lo) / (hi - lo) - 1


class _Piece:
    """The star in one detector and order, and how well it follows the telluric model for a given correction."""

    def __init__(self, wave, flux, model_wave, model_flux):
        self.wave, self.model = wave, (model_wave, model_flux)
        self.x = _x(wave, wave[0], wave[-1])
        self.use = np.abs(self.x) < 0.98  # the edges are spoiled by the running mean
        self.star = np.clip(_lines(flux), -1, 1)

    def match(self, coef, part=None) -> float:
        """Correlation (-1 to 1) of star and model with the correction ``coef``."""
        use = self.use if part is None else self.use & part
        model = _lines(np.interp(self.wave * (1 + _velocity(self.x, coef) / C_KMS), *self.model))[use]
        star = self.star[use]
        star, model = star - star.mean(), model - model.mean()
        return float(star @ model / np.sqrt((star @ star) * (model @ model) + 1e-30))

    def shift(self, part, limit: float = 100.0) -> tuple[float, float]:
        """Best constant shift (km/s) of a part of the piece and its match."""
        best = max((self.match((v, 0, 0), part), v) for v in np.arange(-limit, limit + 1, 2.0))
        return best[1], best[0]

    def fit(self) -> tuple[np.ndarray, float]:
        """Best correction (a, b, c) and its match; c is used only when it helps clearly."""
        _, a, b = max((self.match((a, b, 0)), a, b) for a in range(-70, 71, 5) for b in range(-30, 31, 6))
        options = {"xatol": 0.2, "fatol": 1e-6}
        line = minimize(lambda p: -self.match((*p, 0)), (a, b), method="Nelder-Mead",
                        options={"initial_simplex": [[a, b], [a + 5, b], [a, b + 5]], **options})
        a, b = line.x
        curve = minimize(lambda p: -self.match(p), (a, b, 0), method="Nelder-Mead",
                         options={"initial_simplex": [[a, b, 0], [a + 3, b, 0], [a, b + 3, 0], [a, b, 5]], **options})
        if line.fun - curve.fun > CURVE_GAIN:
            return curve.x, float(-curve.fun)
        return np.array([a, b, 0.0]), float(-line.fun)


def check_piece(wave, flux, model_wave, model_flux) -> dict:
    """Compare one piece with the telluric model: status ``fine``, ``corrected`` or ``unmeasured``, and the correction."""
    piece = _Piece(wave, flux, model_wave, model_flux)
    before = piece.match((0, 0, 0))
    halves = [piece.shift(piece.x < 0), piece.shift(piece.x >= 0)]
    coef, after = piece.fit()
    v = _velocity(piece.x, coef)
    good = after > MIN_MATCH and np.ptp(v) < MAX_CHANGE
    off = max((abs(s) for s, m in halves if m > 0.5), default=0.0) > MIN_SHIFT and np.abs(v).max() > MIN_SHIFT
    status = "unmeasured" if not good else "corrected" if off and after - before > MIN_GAIN else "fine"
    return {"lo": float(wave[0]), "hi": float(wave[-1]), "status": status,
            "coef": [float(c) for c in coef] if status == "corrected" else [0.0, 0.0, 0.0],
            "match_before": before, "match_after": after if status == "corrected" else before}


def _predict_unmeasured(table: list[dict]) -> None:
    """When most of the night is off, correct the pieces without telluric lines with the trend of the others."""
    known = [t for t in table if t["status"] != "unmeasured"]
    wrong = [t for t in known if t["status"] == "corrected"]
    if len(wrong) < 5 or len(wrong) < MOST * len(known):
        return
    def middle(t):
        return (0.5 * (t["lo"] + t["hi"]) - 4200) / 800

    chips = sorted({t["chip"] for t in wrong})
    design = np.array([[t["chip"] == c for c in chips] + [middle(t)] for t in wrong], float)
    value = np.array([t["coef"][0] + t["coef"][2] / 3 for t in wrong])  # mean of the piece
    weight = np.ones(len(value))
    for _ in range(50):  # robust: a few wrong fits must not matter
        p = np.linalg.lstsq(design * weight[:, None], value * weight, rcond=None)[0]
        weight = 1 / (1 + ((value - design @ p) / 5) ** 2)
    slope = float(np.median([t["coef"][1] for t in wrong]))
    offset = dict(zip(chips, p))
    for t in table:
        if t["status"] == "unmeasured":
            a = offset.get(t["chip"], float(np.mean(p[:-1]))) + p[-1] * middle(t)
            t.update(status="predicted", coef=[float(a), slope, 0.0])


def check_night(extr: str | Path) -> list[dict] | None:
    """Check every piece of one night; None if the night has no molecfit telluric model (K, H, or older reductions)."""
    from astropy.io import fits

    extr = Path(extr)
    if not (extr / STAR).is_file() or not (extr / MODEL).is_file():
        return None
    model = fits.getdata(extr / MODEL, 1)
    wave = np.asarray(model["mlambda"], float) * 1000  # um -> nm
    flux = np.asarray(model["mtrans"], float)
    good = np.isfinite(wave) & np.isfinite(flux) & (wave > 0)
    if good.sum() < 1000:
        return None
    order = np.argsort(wave[good])
    model_wave, model_flux = wave[good][order], flux[good][order]
    table = []
    with fits.open(extr / STAR) as hdus:
        for chip in (1, 2, 3):
            data = hdus[chip].data
            for name in data.dtype.names:
                if not name.endswith("_01_WL"):
                    continue
                w, f = np.asarray(data[name], float), np.asarray(data[name[:-2] + "SPEC"], float)
                ok = np.isfinite(w) & np.isfinite(f) & (w > 0)
                if ok.sum() < 1000:
                    continue
                table.append({"chip": chip, "order": name[:2], **check_piece(w[ok], f[ok], model_wave, model_flux)})
    _predict_unmeasured(table)
    return sorted(table, key=lambda t: t["lo"])


def check_star(star: np.ndarray, model: np.ndarray) -> list[dict]:
    """Shift of every part of a pycrires star (wavelength nm, flux) against the sky's transmission (same columns).

    Only a check: ``status`` is ``fine``, ``shifted``, or ``unmeasured`` (too few lines, or no clear match).
    """
    star = star[np.isfinite(star[:, :2]).all(1)]
    star, model = star[np.argsort(star[:, 0])], model[np.argsort(model[:, 0])]
    step = np.diff(star[:, 0])
    table = []
    for piece in np.split(star, np.where(step > 50 * np.median(step))[0] + 1):
        if len(piece) < 1000:
            continue
        for part in np.array_split(piece, PARTS):
            p = _Piece(part[:, 0], part[:, 1], model[:, 0], model[:, 1])
            lines = _lines(np.interp(part[:, 0], model[:, 0], model[:, 1]))[p.use].std()
            shift, best = p.shift(p.use, STAR_LIMIT)
            here = p.match((0, 0, 0))
            measured = lines > MIN_LINES and (best > MIN_MATCH or best > WEAK_MATCH[0] and best - here > WEAK_MATCH[1])
            wrong = measured and abs(shift) > MIN_SHIFT and best - here > MIN_GAIN
            table.append({"lo": float(part[0, 0]), "hi": float(part[-1, 0]), "match_before": here, "match_after": best,
                          "shift": float(shift), "status": "shifted" if wrong else "fine" if measured else "unmeasured"})
    return table


def pycrires_warning(night: str | Path) -> str | None:
    """Warning text when the star of a pycrires night (K, H, J) does not follow the sky model; None if it does."""
    star, model = Path(night) / "star.dat", Path(night) / "extr" / SKY_MODEL
    if not star.is_file() or not model.is_file():
        return None
    import pandas as pd

    table = check_star(pd.read_csv(star, sep=r"\s+", header=None, usecols=[0, 1]).to_numpy(float), np.loadtxt(model))
    wrong = [t for t in table if t["status"] == "shifted"]
    if len(wrong) < MIN_PARTS:
        return None
    checked = sum(t["status"] != "unmeasured" for t in table)
    return (f"the star does not match the telluric lines in {len(wrong)} of {checked} checked parts; the wavelengths are "
            "NOT corrected, look at the slit_curv and correct_wavelengths_2d steps of the reduction:\n  "
            + "\n  ".join(f"{t['lo']:.0f}-{t['hi']:.0f} nm: {t['shift']:+.0f} km/s" for t in wrong))


def night_corrections(extr: str | Path, cache: str | Path) -> list[dict] | None:
    """:func:`check_night`, kept in ``cache`` until the reduction changes."""
    extr, cache = Path(extr), Path(cache)
    stamp = [(extr / f).stat().st_mtime if (extr / f).is_file() else None for f in (STAR, MODEL)]
    if None in stamp:
        return None
    if cache.is_file():
        old = json.loads(cache.read_text())
        if old.get("stamp") == stamp:
            return old["pieces"]
    table = check_night(extr)
    cache.write_text(json.dumps({"stamp": stamp, "pieces": table}, indent=1))
    return table


def corrected(wave: np.ndarray, table: list[dict]) -> np.ndarray:
    """``wave`` (nm) with the corrections of ``table`` applied."""
    wave = np.array(wave, float)
    shift = np.zeros(len(wave))
    for t in table:
        if t["status"] in ("corrected", "predicted"):
            inside = (wave >= t["lo"] - 0.02) & (wave <= t["hi"] + 0.02)
            shift[inside] = _velocity(_x(wave[inside], t["lo"], t["hi"]), t["coef"])
    return wave * (1 + shift / C_KMS)


def describe(table: list[dict]) -> list[str]:
    """One line for each piece that was corrected."""
    return ["%.0f-%.0f nm: %+.0f km/s (%+.0f to %+.0f)%s" % (
        t["lo"], t["hi"], t["coef"][0], *_velocity(np.array([-1.0, 1.0]), t["coef"]),
        ", from the trend of the other pieces" if t["status"] == "predicted" else "")
        for t in table if t["status"] in ("corrected", "predicted")]
