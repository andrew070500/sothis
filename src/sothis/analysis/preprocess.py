"""Clean an extracted spectrum and prepare it for the CCF.

Steps:

1. drop NaN flux; optionally keep only the wavelengths the telluric mask kept
2. per spectrum (one per slit row for all-rows files): cut into chunks at
   wavelength gaps, crop each chunk by ``crop_nm`` at both ends, iteratively
   remove points more than ``std_treshold`` sigma off (broadened by ``peak_width``)
   (orders found unreliable, see :mod:`sothis.analysis.bad_orders`, are left out here)
3. drop spectra left with fewer than ``min_points`` points
4. optionally subtract the star's leftover lines (see :mod:`sothis.analysis.star_lines`)
5. per spectrum: flux deviation, asymmetric-least-squares baseline,
   baseline-subtracted flux

Input: ``postavg_*.dat`` from the PSF subtraction / pycrires, space separated,
planet files: 4 columns (wavelength, flux, error, wok) from the L/M PSF
subtraction or 5 from pycrires (+ additional error); all-rows files
(``*all_rows*``): 5 columns (+ rho_px), or 6 from pycrires (+ additional error). The file name decides which.
Output: ``<name>_preprocessed.csv`` next to the input.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .bad_orders import outside

log = logging.getLogger("sothis")


@dataclass
class PreprocessOptions:
    """Tuning of the preprocessing (sigma clipping, cropping, chunking); set via ``analyse: preprocess_options:``."""
    std_treshold: float = 4  # sigma for the iterative clipping
    peak_width: int = 2  # pixels removed left and right of each outlier
    crop_nm: float = 0.8  # cropped from both ends of each chunk
    chunk_gap: float = 1000  # a gap > chunk_gap x mean step starts a new chunk
    min_points: int = 100  # spectra with fewer points after cleaning are dropped


def read_extracted(path: str | Path, all_rows: bool | None = None) -> tuple[pd.DataFrame, bool]:
    """Read a postavg_*.dat file. Returns (spectrum, all_rows).

    ``all_rows`` defaults to "all_rows" in the file name: the column count alone
    can't tell, because pycrires planet files carry a 5th (error) column too.
    """
    if all_rows is None:
        all_rows = "all_rows" in Path(path).name
    columns = ["wavelength", "flux", "error", "wok", "rho_px"]
    if all_rows and pd.read_csv(path, sep=" ", header=None, nrows=1).shape[1] == 6:
        columns.append("additional_error")
    spectrum = pd.read_csv(
        path,
        names=columns,
        dtype=np.float64,
        sep=" ",
        header=None,
    )
    if not all_rows:
        # single spectrum: exactly the column names (and output) of the original script
        spectrum.columns = ["wavelength", "flux", "error", "?", "additional_error"]
    return spectrum, all_rows


def read_telluric_mask(star_folder: str | Path, observation: str) -> pd.DataFrame:
    """The cleaned stellar spectrum locate_telluric_lines.py wrote for <date>_<setting>."""
    folder = Path(star_folder) / observation
    files = sorted(p for p in os.listdir(folder) if p.endswith(".dat")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(
            f"No stellar .dat file in {folder}; run locate_telluric_lines.py (sothis analyse --steps tellurics) first."
        )
    return pd.read_csv(folder / files[0], names=["wavelength", "flux"], dtype=np.float64, sep=" ", header=None)


def clip_spectrum(spectrum: pd.DataFrame, gap_treshold: float, opts: PreprocessOptions) -> pd.DataFrame | None:
    """Cut ONE spectrum into chunks, then iterative std removal in each chunk. None if nothing is left."""
    spectrum_cleaned = spectrum.copy(deep=True)
    if spectrum_cleaned.empty:
        return None

    # locate the chunks
    mask = spectrum_cleaned["wavelength"].diff() > gap_treshold
    splits_low = list(spectrum_cleaned["wavelength"][mask])  # lower bound of each chunk
    splits_high = list(spectrum_cleaned["wavelength"][mask.shift(-1, fill_value=False)])  # upper bound of the previous one

    if len(splits_low) == 0:
        # no gap at all (e.g. a row that only has one order): just one chunk
        intervals = [(spectrum_cleaned["wavelength"].min(), spectrum_cleaned["wavelength"].max())]
    else:
        intervals = [(splits_low[i], splits_high[i + 1]) for i in range(len(splits_low) - 1)]
        intervals = (
            [(spectrum_cleaned["wavelength"].min(), splits_high[0])]
            + intervals
            + [(splits_low[-1], spectrum_cleaned["wavelength"].max())]
        )

    # crop each interval
    intervals = [(lo + opts.crop_nm, hi - opts.crop_nm) for lo, hi in intervals]

    chunks = [
        spectrum_cleaned[spectrum_cleaned["wavelength"].between(lo, hi)].copy(deep=True)
        for lo, hi in intervals
    ]

    # iterative std removal
    for i, chunk in enumerate(chunks):
        while True:
            chunk["flux.deviation"] = (chunk["flux"] - chunk["flux"].mean()) / chunk["flux"].std()
            mask = np.abs(chunk["flux.deviation"]) > opts.std_treshold
            # broaden the mask by the assumed width of the peaks
            for s in range(opts.peak_width + 1):
                mask |= mask.shift(s, fill_value=False) | mask.shift(-s, fill_value=False)
            if mask.sum() == 0:
                break
            chunk = chunk[~mask].copy(deep=True)
        chunks[i] = chunk

    chunks = [chunk for chunk in chunks if not chunk.empty]
    if len(chunks) == 0:
        return None
    return pd.concat(chunks)


def prepare_for_ccf(spectrum: pd.DataFrame) -> pd.DataFrame:
    """Deviation, baseline and baseline-subtracted flux of ONE spectrum (modified in place and returned)."""
    from pybaselines import Baseline

    spectrum["flux.deviation"] = (spectrum["flux"] - spectrum["flux"].mean()) / spectrum["flux"].std()
    baseline, _ = Baseline().asls(spectrum["flux"], lam=1e13, p=0.5)
    spectrum["flux.baseline"] = baseline
    spectrum["flux.no_baseline"] = spectrum["flux"] - spectrum["flux.baseline"]
    spectrum["flux.no_baseline.deviation"] = (
        spectrum["flux.no_baseline"] - spectrum["flux.no_baseline"].mean()
    ) / spectrum["flux.no_baseline"].std()
    return spectrum


def preprocess_spectrum(
    spectrum: pd.DataFrame,
    all_rows: bool,
    opts: PreprocessOptions | None = None,
    telluric_mask: pd.DataFrame | None = None,
    label: str = "",
    star: tuple[np.ndarray, np.ndarray] | None = None,
    bad_orders: list[tuple[float, float, str]] | None = None,
) -> pd.DataFrame:
    """Clean and baseline one extracted spectrum (all rows: every row on its own).

    ``star`` = (wavelength, flux) of the star: its leftover lines are fitted to
    and subtracted from every spectrum. None: no subtraction.
    ``bad_orders``: (first nm, last nm, why) of the orders to leave out.
    """
    opts = opts or PreprocessOptions()
    cleaned = spectrum[spectrum["flux"].notna()].copy(deep=True)

    if telluric_mask is not None:
        # the same wavelengths are removed in every row, so one pass is enough
        cleaned = cleaned[cleaned["wavelength"].isin(telluric_mask["wavelength"])].copy(deep=True)

    if all_rows:
        spectra = [(f"row {rho:+g} px", row) for rho, row in cleaned.groupby("rho_px", sort=True)]
    else:
        spectra = [("the spectrum", cleaned)]

    # The chunk gap comes ONCE from the most complete row, so every row is cut at the
    # same places even if border rows lack some orders (single spectrum: as before).
    reference = max(spectra, key=lambda s: len(s[1]))[1]
    gap_treshold = reference["wavelength"].diff().mean() * opts.chunk_gap

    clipped = []
    for row_label, row in spectra:
        row_cleaned = clip_spectrum(row, gap_treshold, opts)
        if row_cleaned is not None and bad_orders:
            row_cleaned = row_cleaned[outside(row_cleaned["wavelength"].to_numpy(), bad_orders)].copy(deep=True)
        if row_cleaned is None or len(row_cleaned) < opts.min_points:
            log.warning("%s %s: not enough data left, dropped", label, row_label)
            continue
        clipped.append(row_cleaned)
    if not clipped:
        raise RuntimeError(f"{label}: no spectrum survived the cleaning")

    if star is not None:
        from .star_lines import subtract_star_lines

        clipped = subtract_star_lines(clipped, star)

    kept = sum(len(c) for c in clipped)
    log.info("%s: data loss %.1f%%, %d of %d spectra kept", label, 100 * (1 - kept / len(spectrum)),
             len(clipped), len(spectra))
    return pd.concat([prepare_for_ccf(row) for row in clipped])


def output_path(path: str | Path) -> Path:
    """``<name>_preprocessed.csv`` next to the input ``<name>.dat``."""
    path = Path(path)
    return path.with_name(path.name.replace(".dat", "_preprocessed.csv"))


def preprocess_file(
    path: str | Path,
    opts: PreprocessOptions | None = None,
    star_folder: str | Path | None = None,
    cut_telluric: bool = False,
    subtract_star: bool = False,
    corrections: list[dict] | None = None,
    scatter_errors: bool = False,
    bad_orders: list[tuple[float, float, str]] | None = None,
) -> Path:
    """Preprocess one postavg_*.dat in an observation folder <date>_<setting>; returns the csv path.

    ``corrections``: wavelength corrections of the night (see :mod:`sothis.analysis.wavelength_check`).
    ``scatter_errors``: rescale the errors to the scatter of the flux (see :mod:`sothis.analysis.error_check`);
    a warning is given in any case if they do not agree.
    ``bad_orders``: orders to leave out, from :func:`sothis.analysis.bad_orders.find_bad_orders`.
    """
    path = Path(path)
    if path.suffix != ".dat":
        raise ValueError(f"{path.name}: expected a .dat file")
    spectrum, all_rows = read_extracted(path)
    mask = None
    if cut_telluric:
        if star_folder is None:
            raise ValueError("cut_telluric needs star_folder")
        mask = read_telluric_mask(star_folder, path.parent.name)
    star = None
    if subtract_star:
        from .star_lines import find_star, read_star

        if star_folder is None:
            raise ValueError("subtract_star needs star_folder")
        star = read_star(find_star(star_folder, path.parent.name))
    result = preprocess_spectrum(spectrum, all_rows, opts, mask, label=f"{path.parent.name}/{path.name}", star=star,
                                 bad_orders=bad_orders)
    from .error_check import check_errors

    message = check_errors(result, all_rows, f"{path.parent.name}/{path.name}", scatter_errors)
    if message:
        log.warning("%s", message)
    if corrections:
        from .wavelength_check import corrected

        # last: until here star, telluric mask and planet are on the same (uncorrected) wavelengths
        result["wavelength"] = corrected(result["wavelength"].to_numpy(), corrections)
    out = output_path(path)
    result.to_csv(out, index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry: preprocess one extracted ``.dat`` file."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="postavg_*.dat files inside <date>_<setting> folders")
    d = PreprocessOptions()
    p.add_argument("--std-treshold", type=float, default=d.std_treshold)
    p.add_argument("--peak-width", type=int, default=d.peak_width)
    p.add_argument("--crop-nm", type=float, default=d.crop_nm)
    p.add_argument("--cut-telluric", action="store_true")
    p.add_argument("--subtract-star-lines", action="store_true")
    p.add_argument("--star-folder", help="folder with <date>_<setting>/ stellar spectra")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    opts = PreprocessOptions(std_treshold=a.std_treshold, peak_width=a.peak_width, crop_nm=a.crop_nm)
    for f in a.files:
        log.info("wrote %s", preprocess_file(f, opts, a.star_folder, a.cut_telluric, a.subtract_star_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
