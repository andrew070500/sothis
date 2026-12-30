"""Free retrieval: parameters, nested sampling and results. Run by ``sothis retrieve``.

    python -m sothis.retrieval.retrieve settings.json

Runs as its own process because the number of threads has to be fixed before
BeAR is loaded: on a CPU many models run side by side, each on one core.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as spectra
from . import opacities
from .forward import Grid, Planet, broadening_kernel, eddington_profile, gradient_profile, node_profile, read_star
from .likelihood import Likelihood

log = logging.getLogger("sothis")

# Uniform priors. The names starting with log_ are log10.
VMR_PRIOR = (-10.0, -1.0)
PRIORS = {
    "log_g": (3.5, 5.0),  # cm/s2
    "vsini": (1.0, 50.0),  # km/s
    "velocity": (-20.0, 20.0),  # km/s, on top of the planet's calculated velocity
}
PROFILES = {
    "eddington": {"T_int": (500.0, 3000.0), "log_k_IR": (-4.0, 0.5)},
    "nodes": {"T_bottom": (1000.0, 8000.0)} | {f"T_ratio_{i}": (0.3, 1.0) for i in range(1, 7)},
    # dlnT/dlnP; smaller in the thin upper half, where the temperature of a planet far from its star falls slowly
    "gradients": {"T_1bar": (500.0, 5000.0)} | {f"T_gradient_{i}": (0.0, 0.4 if i < 4 else 0.2) for i in range(1, 8)},
}
CLOUD_PRIORS = {
    "log_P_cloud": (-4.0, 1.5),  # base, bar
    "log_k_cloud": (-4.0, 2.0),  # opacity at the base, cm2/g
    "f_sed": (0.0, 10.0),  # how fast it thins out above the base
}
CLOUD_SLOPE_PRIOR = {"cloud_slope": (-4.0, 0.0)}  # with clouds: power; opacity ~ wavelength^slope, 0 = grey
REPORT_SECONDS = 300
NODE_PRESSURE = np.logspace(2, -6, 7)  # bar, T_bottom and T_gradient_1 at the first one


def gaussian_priors(settings: dict) -> dict[str, tuple[float, float]]:
    """{parameter: (mean, error)} of the priors given as ``{mean: .., error: ..}``."""
    found = {}
    for name, value in (settings.get("priors") or {}).items():
        if isinstance(value, dict):
            if set(value) != {"mean", "error"} or not float(value["error"]) > 0:
                raise ValueError(f"retrieve.priors.{name}: give {{mean: number, error: number above 0}}, not {value}")
            found[name] = (float(value["mean"]), float(value["error"]))
    return found


def parameter_ranges(settings: dict) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """(free parameters with their range, fixed parameters) of a run. Gaussian priors: mean +- 5 errors."""
    ranges: dict = {f"log_{s}": VMR_PRIOR for s in settings["species"]}
    ranges |= PROFILES[settings["profile"]] | PRIORS | (CLOUD_PRIORS if settings["clouds"] else {})
    ranges |= CLOUD_SLOPE_PRIOR if settings["clouds"] == "power" else {}
    given = settings.get("priors") or {}
    unknown = set(given) - set(ranges) - {"radius"}  # used only if given, see likelihood.py
    if unknown:
        raise ValueError(f"retrieve.priors: unknown {sorted(unknown)}; this run has {[*ranges, 'radius']}")
    free, fixed, gaussian = {}, {}, gaussian_priors(settings)
    for name, value in {**ranges, **given}.items():
        if isinstance(value, (int, float)):
            fixed[name] = float(value)
        elif name in gaussian:
            mean, error = gaussian[name]
            free[name] = (mean - 5 * error, mean + 5 * error)
        elif len(value) == 2 and float(value[0]) < float(value[1]):
            free[name] = (float(value[0]), float(value[1]))
        else:
            raise ValueError(f"retrieve.priors.{name}: give [lowest, highest], {{mean: , error: }} or one number, "
                             f"not {value}")
    slope = np.atleast_1d(free.get("cloud_slope", fixed.get("cloud_slope", 0.0)))
    low, high = CLOUD_SLOPE_PRIOR["cloud_slope"]
    if slope.min() < low or slope.max() > high:
        raise ValueError(f"retrieve.priors.cloud_slope has to stay between {low:g} and {high:g} (a Gaussian: 5 errors)")
    if settings.get("photometry") and not {"radius"} & {*free, *fixed}:
        raise ValueError("retrieve.photometry needs a radius in priors")
    if min(free.get("radius", [fixed.get("radius", 1)])) <= 0:
        raise ValueError("retrieve.priors.radius: Jupiter radii, above 0")
    return free, fixed


class Model:
    """Parameters -> spectrum of the planet as a contrast, on the wavelengths of the opacity tables."""

    def __init__(self, settings: dict, tables: Path):
        self.settings = settings
        self.species = settings["species"]
        self.planet = Planet(tables, self.species, settings["gpu"], settings["clouds"], settings["levels"])
        self.grid = Grid(self.planet.wavelength)
        star = settings.get("star_file")
        self.star = read_star(star, self.planet.wavelength) if star else np.ones(len(self.planet.wavelength))

    def temperature(self, p: dict[str, float]) -> np.ndarray:
        """Temperature at every level, bottom to top."""
        pressure = self.planet.pressure
        if self.settings["profile"] == "eddington":
            return eddington_profile(pressure, p["T_int"], 10 ** p["log_k_IR"], p["log_g"])
        if self.settings["profile"] == "gradients":
            return gradient_profile(pressure, p["T_1bar"], [p[f"T_gradient_{i}"] for i in range(1, 8)], NODE_PRESSURE)
        return node_profile(pressure, p["T_bottom"], [p[f"T_ratio_{i}"] for i in range(1, 7)], NODE_PRESSURE)

    def flux(self, p: dict[str, float], only: str | None = None) -> np.ndarray:
        """Flux of the planet [erg/s/cm2/cm] as the spectrograph sees it. ``only``: just this species."""
        vmr = {s: 10 ** p[f"log_{s}"] if only in (None, s) else 0.0 for s in self.species}
        cloud = None
        if self.settings["clouds"]:
            cloud = (10 ** p["log_P_cloud"], 10 ** p["log_k_cloud"], p["f_sed"])
            cloud += (p["cloud_slope"],) if self.settings["clouds"] == "power" else ()
        flux = self.planet.spectrum(self.temperature(p), vmr, p["log_g"], cloud)
        kernel = broadening_kernel(self.grid.step_kms, p["vsini"], self.settings["epsilon"], self.settings["resolution"])
        return self.grid.convolve(flux, kernel)

    def contrast(self, p: dict[str, float]) -> np.ndarray:
        """Planet / star, for a planet of 1 Jupiter radius (the flux scales take the rest)."""
        return self.flux(p) / self.star


class Photometry:
    """Measured planet / star contrasts in broad bands, compared with the model where it is calculated.

    ``bands``: list of {wavelengths: [nm, nm], contrast, error}. Every band is taken as a box.
    """

    def __init__(self, bands: list[dict], wavelength: np.ndarray, star: np.ndarray, step: float):
        self.bands, self.weights = bands, []
        self.measured = np.array([b["contrast"] for b in bands], float)
        self.error = np.array([b["error"] for b in bands], float)
        self.covered = []
        for band in bands:
            low, high = band["wavelengths"]
            inside = (wavelength >= low) & (wavelength <= high)
            self.covered.append(float((wavelength[inside] * step).sum() / (high - low)))
            if self.covered[-1] < 0.1:
                raise ValueError(f"retrieve.photometry: the spectra cover only {100 * self.covered[-1]:.0f}% of "
                                 f"{low:g} to {high:g} nm")
            weight = np.where(inside, star * wavelength, 0)  # equal steps in ln(wavelength)
            self.weights.append(weight / weight.sum())

    def model(self, contrast: np.ndarray, radius: float) -> np.ndarray:
        """Contrast in every band, for ``contrast`` of a planet of 1 Jupiter radius."""
        return radius ** 2 * np.array([w @ contrast for w in self.weights])

    def lnl(self, contrast: np.ndarray, radius: float) -> float:
        """ln(likelihood) of the measurements, 0 for a perfect match."""
        return float(-0.5 * (((self.model(contrast, radius) - self.measured) / self.error) ** 2).sum())


class Retrieval:
    """Model and data of one run; ``lnl`` is what the sampler calls."""

    def __init__(self, settings: dict, data: list[spectra.Piece], tables: Path):
        self.settings = settings
        self.free, self.fixed = parameter_ranges(settings)
        self.names = list(self.free)
        self.model = Model(settings, tables)
        self.photometry = None
        if settings.get("photometry"):
            self.photometry = Photometry(settings["photometry"], self.model.planet.wavelength, self.model.star,
                                         self.model.grid.step)
        self.likelihood = Likelihood(data, self.model.grid, settings["flux_scale"], settings.get("flux_error", 0.1),
                                     settings.get("free_flux"), settings.get("noise_factor", 1.0))

    def parameters(self, values) -> dict[str, float]:
        """All parameters by name, the fixed ones included."""
        return {**self.fixed, **dict(zip(self.names, map(float, values)))}

    def lnl(self, values) -> float:
        """ln(likelihood) relative to a spectrum without a planet."""
        p = self.parameters(values)
        if sum(10 ** p[f"log_{s}"] for s in self.model.species) > 0.5:
            return -1e100  # no longer an atmosphere of hydrogen and helium
        contrast = self.model.contrast(p)
        value = self.likelihood(contrast, p["velocity"], p.get("radius"))
        if self.photometry:
            value += self.photometry.lnl(contrast, p["radius"])
        return float(value)


_RUN: Retrieval | None = None  # the pool's processes inherit it: tables and data are in memory once


def _lnl(values) -> float:
    assert _RUN is not None
    return _RUN.lnl(values)


def sample(run: Retrieval, folder: Path, cores: int) -> dict:
    """Nested sampling with nautilus; continues an interrupted run from ``folder/checkpoint.hdf5``."""
    from nautilus import Sampler

    global _RUN
    _RUN = run
    ranges, settings = np.array(list(run.free.values())), run.settings
    gaussian = gaussian_priors(settings)
    normal = np.array([gaussian.get(name, (np.nan, np.nan)) for name in run.names])
    if cores > 1:
        run.model.planet.load_all()
    pool = multiprocessing.get_context("fork").Pool(cores) if cores > 1 else None
    try:
        sampler = Sampler(_unit_to_range, _lnl, n_dim=len(ranges), n_live=settings["live_points"], pool=pool,
                          seed=settings["seed"], prior_kwargs={"ranges": ranges, "normal": normal}, filepath=folder / "checkpoint.hdf5",
                          n_batch=max(cores, 1) * max(1, round(100 / max(cores, 1))))
        if sampler.n_like:
            log.info("continuing after %d models", sampler.n_like)
        while not sampler.run(discard_exploration=True, n_eff=settings["effective_samples"], timeout=REPORT_SECONDS):
            log.info("%s  %d models, %s", time.strftime("%H:%M"), sampler.n_like,
                     f"{sampler.n_eff:.0f} of {settings['effective_samples']} effective samples" if sampler.explored
                     else f"still narrowing down (live points hold {100 * sampler.f_live:.0f}% of the evidence, "
                          "goes on until 1%)")
        points, log_w, log_l = sampler.posterior()
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    return {"points": points, "weights": np.exp(log_w - log_w.max()), "lnl": log_l, "lnz": float(sampler.log_z),
            "evaluations": int(sampler.n_like), "effective": float(sampler.n_eff)}


def _unit_to_range(unit, ranges, normal):
    from scipy.special import ndtri

    values = ranges[:, 0] + unit * (ranges[:, 1] - ranges[:, 0])
    gaussian = normal[:, 0] + normal[:, 1] * ndtri(np.clip(unit, 1e-7, 1 - 1e-7))
    return np.where(np.isnan(normal[:, 0]), values, gaussian)


def quantiles(x: np.ndarray, weights: np.ndarray, q=(0.16, 0.5, 0.84)) -> np.ndarray:
    """Weighted quantiles."""
    order = np.argsort(x)
    c = np.cumsum(weights[order])
    return np.interp(np.array(q) * c[-1], c - 0.5 * weights[order], x[order])


# ---------------------------------------------------------------- results
def template(run: Retrieval, p: dict[str, float], only: str | None = None) -> pd.DataFrame:
    """The model as a CCF template: same columns as create_model_prt.py writes."""
    from pybaselines import Baseline

    grid, wavelength = run.model.grid, run.model.planet.wavelength
    flux = run.model.flux(p, only)
    base, star_base = np.empty_like(flux), np.empty_like(flux)
    has_star = bool(run.settings.get("star_file"))
    star = run.model.star
    for a, b in zip(grid.first, grid.last):  # stretch by stretch: nothing is known in the gaps
        half = min(int(40 / np.median(np.diff(wavelength[a:b]))), (b - a) // 2 - 1)
        base[a:b] = Baseline().ipsa(flux[a:b], half_window=half)[0]
        star_base[a:b] = Baseline().asls(star[a:b], lam=1e13, p=0.95)[0]
    table = pd.DataFrame({"wavelength": wavelength, "flux": flux, "flux.no_baseline": flux - base})
    if has_star:
        table["stellar_flux"], table["stellar_flux.baseline"] = star, star_base
        table["contrast"] = flux / star
    lines = (flux - base) / star
    weight = np.abs(np.diff(lines, prepend=lines[0]))
    weight[grid.first] = 0
    step = np.median(np.diff(wavelength))
    smooth = pd.Series(weight).rolling(int(5 / step), center=True, min_periods=1).sum()
    smooth = smooth.rolling(int(5 / step), center=True, min_periods=1).median()
    table["weight"] = weight / weight.std()
    table["weight.smooth"] = smooth / smooth.std()
    table["weight.mask"] = (table["weight.smooth"] > 0.1).astype(int)
    return table


def template_name(run: Retrieval, p: dict[str, float], species: list[str]) -> str:
    """File name with the ``species-``, ``vmr-`` and ``planet-`` parts the CCF step reads."""
    wl = run.model.planet.wavelength
    names = "-".join(s.partition("__")[0].replace("-", "") for s in species)
    vmr = "-".join(f"{10 ** p[f'log_{s}']:.2e}" for s in species)
    return (f"retrieved_wl-{wl[0]:.0f}nm-{wl[-1]:.0f}nm_species-{names}_vmr-{vmr}_logg-{p['log_g']:.2f}"
            f"_rot-{p['vsini']:.1f}kms_planet-{run.settings['planet'].replace(' ', '')}.csv")


def write_results(run: Retrieval, result: dict, folder: Path) -> dict:
    """Posterior, summary, per-night table, templates and plots in ``folder``."""
    points, weights = result["points"], result["weights"]
    pd.DataFrame(points, columns=run.names).assign(weight=weights / weights.sum(), lnl=result["lnl"]).to_csv(
        folder / "posterior.csv", index=False, float_format="%.7g")
    best = run.parameters(points[np.argmax(result["lnl"])])
    fit = run.likelihood.fit(run.model.contrast(best), best["velocity"], best.get("radius"))
    summary = {
        "planet": run.settings["planet"], "nights": len(run.likelihood.nights), "delta_lnl": fit["lnl"],
        "lnz": result["lnz"], "evaluations": result["evaluations"], "effective_samples": result["effective"],
        "parameters": {}, "fixed": run.fixed,
    }
    gaussian = gaussian_priors(run.settings)
    if run.photometry:
        seen = run.photometry.model(run.model.contrast(best), best["radius"])
        summary["photometry"] = [{**b, "best_fit": m, "covered": c}
                                 for b, m, c in zip(run.photometry.bands, seen, run.photometry.covered)]
    for i, name in enumerate(run.names):
        low, mid, high = quantiles(points[:, i], weights)
        lo, hi = run.free[name]
        edge = min(mid - lo, hi - mid) < 0.05 * (hi - lo) or low - lo < 0.02 * (hi - lo) or hi - high < 0.02 * (hi - lo)
        summary["parameters"][name] = {"median": mid, "minus": mid - low, "plus": high - mid, "best_fit": best[name],
                                       "prior": [lo, hi], "at_prior_edge": bool(edge)}
        if name in gaussian:
            shift = (mid - gaussian[name][0]) / gaussian[name][1]
            summary["parameters"][name] |= {"prior": dict(zip(("mean", "error"), gaussian[name])),
                                            "at_prior_edge": bool(abs(shift) > 2)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    night_table(run, fit, run.model.contrast(best)).to_csv(folder / "nights.csv", index=False, float_format="%.5g")

    templates = folder / "templates"
    templates.mkdir(exist_ok=True)
    for old in templates.glob("retrieved_*.csv"):
        old.unlink()
    for species in [run.model.species] + ([[s] for s in run.model.species] if len(run.model.species) > 1 else []):
        table = template(run, best, species[0] if len(species) == 1 else None)
        table.to_csv(templates / template_name(run, best, species), index=False, float_format="%.9g")
    from .plots import plot_all

    plot_all(run, result, best, fit, folder)
    return summary


def night_table(run: Retrieval, fit: dict, contrast: np.ndarray) -> pd.DataFrame:
    """Per night: pixels, flux scale, planet / star of the best fit, real noise over the errors, gain in lnL."""
    like, rows = run.likelihood, []
    for night in like.nights:
        mine = np.array([p.night == night for p in like.data])
        group = like.group[mine][0]
        pixels = np.concatenate([p.wavelength for p in like.data if p.night == night])
        seen = np.interp(pixels, run.model.planet.wavelength, contrast)
        rows.append({"night": night, "pixels": int(like.n[mine].sum()), "flux_scale": fit["scale"][group],
                     "flux_scale_error": fit["scale_error"][group],
                     "contrast": fit["scale"][group] * float(np.median(seen)),
                     "median_error_scale": float(np.median(fit["error_scale"][mine])),
                     "delta_lnl": float(fit["piece_lnl"][mine].sum())})
    return pd.DataFrame(rows)


def describe(summary: dict) -> str:
    """The result as text."""
    lines = [f"{summary['planet']}: {summary['nights']} nights, best fit improves ln(L) by {summary['delta_lnl']:.1f} "
             f"over no planet, {summary['evaluations']} models"]
    for name, v in summary["parameters"].items():
        lines.append(f"  {name:14} {v['median']:9.3f}  +{v['plus']:.3f} -{v['minus']:.3f}   best fit {v['best_fit']:.3f}"
                     + ("   REACHES THE EDGE OF ITS PRIOR" if v["at_prior_edge"] else ""))
    for b in summary.get("photometry", []):
        lines.append(f"  {b['wavelengths'][0]:g}-{b['wavelengths'][1]:g} nm: planet / star {b['best_fit']:.2e}, measured "
                     f"{b['contrast']:.2e} +- {b['error']:.1e}")
    return "\n".join(lines)


def retrieve(settings: dict) -> dict:
    """One whole retrieval from the settings of the stage; returns the summary."""
    folder = Path(settings["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    parameter_ranges(settings)  # complain about priors before the slow part
    data = spectra.read_merged(settings["spectrum"], settings["skip"], settings.get("skip_wavelengths"))
    log.info("%d nights, %d pieces of spectrum, %d pixels", len({p.night for p in data}), len(data),
             sum(len(p.flux) for p in data))
    start = time.time()
    tables = opacities.build(settings["tables"], opacities.input_data_path(settings["opacities"]),
                             settings["species"], spectra.regions(data), settings["sampling"])
    run = Retrieval(settings, data, tables)
    log.info("opacity tables %s: %d wavelengths (%.0f s)", tables, len(run.model.planet.wavelength), time.time() - start)
    middle = np.mean(list(run.free.values()), axis=1)
    run.lnl(middle)
    start = time.time()
    run.lnl(middle)
    seconds = time.time() - start
    cores = 1 if settings["gpu"] else settings["cores"]
    log.info("one model takes %.2f s; %d at a time: about %.1f hours per 100 000 models. Free parameters: %s",
             seconds, cores, seconds * 1e5 / cores / 3600, ", ".join(run.names))
    result = sample(run, folder, cores)
    summary = write_results(run, result, folder)
    log.info("%s", describe(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    """Run the retrieval described by a settings file."""
    path = (argv or sys.argv[1:])[0]
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        retrieve(json.loads(Path(path).read_text()))
    except (ImportError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
