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
import json
import sys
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


def run_hipipe(a: argparse.Namespace) -> Path:
    """Reduce the prepared night with hipipe and return its final FITS file."""
    sys.path.insert(0, a.hipipe)
    import hipipe
    from hipipe.utils import ReductionParameters, process_target
    try:  # the 2 s default is shorter than the ESO SkyCalc service often needs
        from skycalc_ipy.core import ESOQueryBase
        ESOQueryBase.REQUEST_TIMEOUT = 300
    except ImportError:
        pass
    params = ReductionParameters(**{"plot": False, "ForMoSA_outputs": False, **json.loads(a.parameters)})
    export = Path(a.workdir) / "export"
    before = {p: p.stat().st_mtime_ns for p in export.glob("*.fits")}
    red = hipipe.Reduction(a.workdir, a.calib, models_path=a.models, log_level=params.log_level)
    if red is None:
        raise SystemExit("hipipe could not start the reduction, see the messages above")
    process_target(red, params)
    new = [p for p in export.glob("*.fits") if before.get(p) != p.stat().st_mtime_ns]
    if len(new) != 1:
        raise SystemExit(f"Expected one new product in {export}, found {len(new)}")
    return new[0]


def main() -> None:
    """Command line used by reducer.py; ``--product`` converts an existing hipipe FITS file, else reduce."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outdir", help="with --product: where the spectra go")
    p.add_argument("--product")
    p.add_argument("--product-list", help="write the path of the new hipipe product to this file")
    for name in ("hipipe", "workdir", "calib", "models"):
        p.add_argument(f"--{name}")
    p.add_argument("--parameters", default="{}")
    a = p.parse_args()
    if a.product:
        write_spectra(Path(a.product), Path(a.outdir))
    else:
        Path(a.product_list).write_text(str(run_hipipe(a)))


if __name__ == "__main__":
    main()
