"""Run hipipe on one prepared night and convert its product to SOTHIS spectra.

Does not import SOTHIS. reducer.py calls it twice: once in the Python that has
hipipe's dependencies, to reduce, and once (``--product``) in SOTHIS's own Python,
to convert.

The conversion is the one behind the existing H-band spectra: divide by the
star, drop NaNs, subtract a parabola per order. The planet is COMP,SCI / STAR,SCI
and the anti spectrum COMP,REF0 / STAR,SCI, scaled to the planet's scatter.
Names follow SOTHIS: ``..._nomodel_0.dat`` is the planet. (The H-band files made
before SOTHIS have the two names the other way round.)

The last digits of the baseline fit depend on the numpy/BLAS build: the same code
gives byte-identical files in some environments and 1e-15 to 1e-14 differences in
others. To reproduce earlier files exactly, run SOTHIS in the environment that made them.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits


def subtract_baseline(wave: pd.Series, flux: np.ndarray, n_bins: int = 10, sigma: float = 2.0) -> np.ndarray:
    """Subtract, order by order, a parabola fitted to sigma-clipped bin medians."""
    out = flux.astype(float)
    diffs = np.diff(wave)
    gaps = np.where(diffs > 1000 * np.nanmedian(np.abs(diffs)))[0] + 1
    bounds = [0, *gaps, len(wave)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        w, f = wave[start:end], out[start:end]
        if len(w) < n_bins:
            continue
        edges = np.linspace(w.iloc[0], w.iloc[-1], n_bins + 1)
        centres, medians = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (w >= lo) & (w < hi)
            if inside.sum():
                centres.append(np.mean(w[inside]))
                medians.append(np.median(f[inside]))
        centres, medians = np.array(centres), np.array(medians)
        keep = np.abs(medians - np.median(medians)) < sigma * np.std(medians)
        if keep.sum() < 3:
            keep[:] = True
        out[start:end] -= np.polyval(np.polyfit(centres[keep], medians[keep], deg=2), w)
    return out


def spectra(product: Path) -> dict[str, pd.DataFrame]:
    """Planet, anti and star tables (wave [nm], flux, error, weight) from a hipipe product."""
    with fits.open(product) as h:
        if "COMP,OFFSET1,SCI" in h:
            raise SystemExit(f"{product} has several offsets; only combined or single-offset data are supported")
        def col(ext, name):
            return h[ext].data[name].astype(float)
        wave = col("WAVE", "recalibrated")
        star = col("STAR,OFFSET0,SCI", "signal")
        noise = np.abs(col("COMP,OFFSET0,SCI", "noise") / star)
        tables = {}
        for name, ext in (("planet", "COMP,OFFSET0,SCI"), ("anti", "COMP,OFFSET0,REF0")):
            tables[name] = pd.DataFrame({"wave": wave, "flux": col(ext, "signal") / star,
                                         "error": noise, "weight": col(ext, "weight")}).dropna()
        tables["star"] = pd.DataFrame({"wave": wave, "flux": star, "error": col("STAR,OFFSET0,SCI", "noise"),
                                       "weight": col("STAR,OFFSET0,SCI", "weight")}).dropna()
    planet, anti = tables["planet"], tables["anti"]
    planet["flux"] = subtract_baseline(planet["wave"], planet["flux"].values)
    anti["flux"] = subtract_baseline(anti["wave"], anti["flux"].values)
    anti["flux"] = anti["flux"] / np.nanstd(anti["flux"]) * np.nanstd(planet["flux"][500:])
    return tables


def write_spectra(product: Path, outdir: Path) -> None:
    """Write star.dat and the planet and anti spectra of one hipipe product."""
    names = {"planet": "postavg_planet_spectrum_bgsub_nomodel_0.dat",
             "anti": "postavg_planet_spectrum_bgsub_anti_nomodel_0.dat", "star": "star.dat"}
    for key, table in spectra(product).items():
        table.to_csv(outdir / names[key], index=False, header=False, sep=" ")
        print(f"wrote {outdir / names[key]} ({len(table)} points)")


def say(msg: str) -> None:
    """Print a time-stamped progress line."""
    print(f"[hirise {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# resumable steps
#
# hipipe keeps its results in memory and process_target() runs all its steps. To
# resume a night without changing hipipe, process_target() is called with a stand-in
# for the Reduction: it passes each call on, or skips it if that step was finished
# before. After each step the Reduction is saved, so a resumed night continues from
# exactly the same numbers.

FIRST, LAST = "read_frames", "planet_spectra"


def step_name(method: str, args: tuple) -> str:
    """``combine_data`` called for the star -> ``combine_data_star``."""
    return "_".join([method, *(str(a.value) for a in args if hasattr(a, "value"))])


class Recorder:
    """Notes the Reduction methods that process_target() calls, without running them."""

    def __init__(self, cls):
        self.cls, self.names = cls, []

    def __getattr__(self, method):
        if not callable(getattr(self.cls, method)):
            raise AttributeError(method)
        return lambda *args, **kw: self.names.append(step_name(method, args))


class Stepper:
    """Passes the calls of process_target() on to the Reduction, skipping the first ``done`` ones."""

    def __init__(self, red, done: int, run):
        self.red, self.done, self.run, self.n = red, done, run, 0

    def __getattr__(self, method):
        call = getattr(self.red, method)
        if not callable(call):
            return call

        def step(*args, **kw):
            self.n += 1
            if self.n > self.done:
                self.run(self.n, step_name(method, args), lambda: call(*args, **kw))
        return step


def _blank(cls):
    """An empty instance: Reduction.__new__ would start a new reduction."""
    return object.__new__(cls)


class _Pickler(pickle.Pickler):
    def reducer_override(self, obj):
        if type(obj).__name__ == "Reduction":
            return _blank, (type(obj),), obj.__dict__
        return NotImplemented


class State:
    """The step markers of one night (``NN_<step>.done``) and hipipe's saved Reduction."""

    def __init__(self, folder: Path, names: list[str]):
        self.folder, self.names, self.saved = folder, names, folder / "reduction.pkl"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "total").write_text(f"{len(names)}\n")  # read by `sothis status`

    def marker(self, i: int) -> Path:
        return self.folder / f"{i:02d}_{self.names[i]}.done"

    def done(self) -> int:
        """Number of steps finished, counted from the first."""
        return next((i for i in range(len(self.names)) if not self.marker(i).exists()), len(self.names))

    def restart_at(self, n: int) -> None:
        """Forget every step from number ``n`` on."""
        for f in self.folder.glob("*.done"):
            if int(f.name[:2]) >= n:
                f.unlink()

    def run(self, i: int, func, save=None):
        """Run step ``i``, save the Reduction (``save(result)``) and leave the marker."""
        say(f"step {i + 1}/{len(self.names)}: {self.names[i]}")
        t0 = time.time()
        out = func()
        if save is not None:
            part = self.saved.with_suffix(".part")
            with open(part, "wb") as fh:
                _Pickler(fh, protocol=5).dump((i + 1, save(out)))
            part.replace(self.saved)
        self.marker(i).write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        say(f"done {self.names[i]} in {time.time() - t0:.0f} s")
        return out

    def load(self, n: int):
        """The Reduction saved after step ``n``, or None if there is none to continue from."""
        try:
            with open(self.saved, "rb") as fh:
                done, red = pickle.load(fh)
        except Exception as exc:  # missing, cut short, or written by other library versions
            say(f"cannot read the saved reduction ({type(exc).__name__}), starting again")
            return None
        return red if done >= n else None


def run_hipipe(a: argparse.Namespace) -> None:
    """Reduce the prepared night with hipipe, step by step; writes the path of its FITS file to ``--product-list``."""
    if a.hipipe not in sys.path:  # a checkout, not the installed hipipe
        sys.path.insert(0, a.hipipe)
    import hipipe
    from hipipe.utils import ReductionParameters, process_target
    try:  # the 2 s default is shorter than the ESO SkyCalc service often needs
        from skycalc_ipy.core import ESOQueryBase
        ESOQueryBase.REQUEST_TIMEOUT = 300
    except ImportError:
        pass
    params = ReductionParameters(**{"plot": False, "ForMoSA_outputs": False, **json.loads(a.parameters)})
    plan = Recorder(hipipe.Reduction)
    with contextlib.redirect_stdout(io.StringIO()):
        process_target(plan, params)
    state = State(Path(a.state), [FIRST, *plan.names, LAST])
    last = len(plan.names)

    done = state.done()
    red = state.load(done) if 0 < done <= last else None
    if red is None and done <= last:
        done = 0
        state.restart_at(0)
    say(f"{done} of {len(state.names)} steps done; next: {(state.names + [''])[done]}")
    if done > last:
        return

    def start():
        red = hipipe.Reduction(a.workdir, a.calib, models_path=a.models, log_level=params.log_level)
        if red is None:
            raise SystemExit("hipipe could not start the reduction, see the messages above")
        return red

    if red is None:
        red = state.run(0, start, save=lambda red: red)
        done = 1
    else:  # hipipe's own log file goes on
        log = logging.getLogger(red._logger.name)
        log.setLevel(params.log_level.upper())
        handler = logging.FileHandler(Path(a.workdir) / "products" / "reduction.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s\t%(levelname)8s\t%(message)s"))
        log.addHandler(handler)

    export = Path(a.workdir) / "export"
    before = {p: p.stat().st_mtime_ns for p in export.glob("*.fits")}

    def run_step(i, name, func):
        def with_product():
            func()
            if i == last:
                new = [p for p in export.glob("*.fits") if before.get(p) != p.stat().st_mtime_ns]
                if len(new) != 1:
                    raise SystemExit(f"Expected one new product in {export}, found {len(new)}")
                Path(a.product_list).write_text(str(new[0]))
        state.run(i, with_product, save=None if i == last else lambda _: red)

    process_target(Stepper(red, done - 1, run_step), params)
    state.saved.unlink(missing_ok=True)  # about 1 GB, not needed any more


def main() -> None:
    """Command line used by reducer.py; ``--product`` converts an existing hipipe FITS file, else reduce."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outdir", help="with --product: where the spectra go")
    p.add_argument("--product")
    p.add_argument("--product-list", help="write the path of the new hipipe product to this file")
    p.add_argument("--state", help="folder for the step markers")
    for name in ("hipipe", "workdir", "calib", "models"):
        p.add_argument(f"--{name}")
    p.add_argument("--parameters", default="{}")
    a = p.parse_args()
    if not a.product:
        run_hipipe(a)
    elif a.state:
        total = int((Path(a.state) / "total").read_text())
        state = State(Path(a.state), [""] * (total - 1) + [LAST])
        state.run(total - 1, lambda: write_spectra(Path(a.product), Path(a.outdir)))
        say("reduction finished")
    else:
        write_spectra(Path(a.product), Path(a.outdir))


if __name__ == "__main__":
    main()
