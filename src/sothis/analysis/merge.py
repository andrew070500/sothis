"""Merge one preprocessed spectrum per observation into a single CCF input table.

Steps:

1. read ``<night>/<name>_preprocessed.csv`` from every observation folder (names
   starting with "20")
2. velocity correction of the wavelengths, per observation date:
   frame "planet":  barycentric + systemic + planet RV (``vrad_tot``)
   frame "system":  barycentric + systemic only (all-rows blind search: a CCF
                    peak at 0 km/s is the star, elsewhere a planet)
   no planet: no correction
3. split every spectrum (every slit row for all-rows files) into chunks at
   wavelength gaps; columns ``<night>[_row<rho>]_<chunk>.<field>`` with field
   wavelength, flux, flux.no_baseline, error, additional_error, error.smooth
   (rolling median of the error over 1000 points)
4. write ``<spectra folder>/<name>_allspectra.parquet`` (and .csv on request)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ._paths import velocity_class

log = logging.getLogger("sothis")

N_ROLLING = 1000
FIELDS = ("flux", "flux.no_baseline", "error", "additional_error")


def observation_folders(spectra_dir: str | Path) -> list[Path]:
    """Observation folders of a spectra/ folder (names start with the year, '20..')."""
    return sorted(p for p in Path(spectra_dir).iterdir() if p.is_dir() and p.name.startswith("20"))


def velocity_correction(spectra: dict[str, pd.DataFrame], planet: str, frame: str = "planet") -> list[float]:
    """Shift each observation's wavelengths to the chosen rest frame (in place). Returns the velocities used."""
    if frame not in ("planet", "system"):
        raise ValueError(f"frame must be 'planet' or 'system', not {frame!r}")
    import astropy.constants as astro_const

    Velocity = velocity_class()
    c_kms = astro_const.c.to("km/s").value
    used = []
    for label, spectrum in spectra.items():
        date = label.split("_")[0]
        v = Velocity.get(planet, date)
        rv = v["vrad_tot"] - (v["vrad_planet"] if frame == "system" else 0.0)
        if not np.isfinite(rv):
            raise ValueError(f"Non-finite radial velocity for {planet!r}, observation {label!r}: {rv}")
        if "wavelength" not in spectrum.columns:
            raise KeyError(f"Observation {label!r} has no 'wavelength' column: {list(spectrum.columns)}")
        used.append(rv)
        spectrum["wavelength"] = spectrum["wavelength"] * (1 + rv / c_kms) ** -1
    what = ("barycentric + systemic velocity correction (system frame)" if frame == "system"
            else f"radial velocity correction for {planet} (planet frame)")
    log.info("Average %s: %.1f km/s", what, float(np.mean(used)))
    return used


def _row_suffix(row) -> str:
    """Label part for a slit row: '' when there is no row column, else '_row<rho>'."""
    if row is None:
        return ""  # old naming when there is no row column
    if pd.isna(row):
        return "_rowNA"
    if isinstance(row, (int, np.integer)):
        return f"_row{row}"
    if isinstance(row, (float, np.floating)) and float(row).is_integer():
        return f"_row{int(row)}"
    return f"_row{row}"


def split_into_chunks(spectra: dict[str, pd.DataFrame], chunk_gap: float = 1000) -> list[pd.DataFrame]:
    """One DataFrame per (observation, row, chunk), with labelled columns."""
    all_chunks = []
    for label, spectrum in spectra.items():
        if "rho_px" in spectrum.columns:
            groups = spectrum.groupby("rho_px", sort=True, dropna=False)
        else:
            groups = [(None, spectrum)]
        for row, row_spectrum in groups:
            row_spectrum = row_spectrum.sort_values("wavelength").reset_index(drop=True)
            if row_spectrum.empty:
                continue
            suffix = _row_suffix(row)
            wavelength = row_spectrum["wavelength"]
            threshold = wavelength.diff().median() * chunk_gap
            gaps = wavelength.diff() > threshold
            splits = [wavelength.min()] + list(wavelength[gaps]) + [wavelength.max() + 1]
            intervals = [(splits[i], splits[i + 1]) for i in range(len(splits) - 1)]
            chunks = [row_spectrum[row_spectrum["wavelength"].between(lo, hi, inclusive="left")]
                      for lo, hi in intervals]
            for i, chunk in enumerate(chunks, start=1):
                if chunk.empty:
                    continue
                name = f"{label}{suffix}_{i}"
                out = pd.DataFrame()
                out[f"{name}.wavelength"] = chunk["wavelength"].reset_index(drop=True)
                for field in FIELDS:
                    if field in chunk.columns:
                        out[f"{name}.{field}"] = chunk[field].reset_index(drop=True)
                    elif field != "additional_error":
                        log.warning("No %s for %s", field, name)
                if f"{name}.error" not in out.columns:
                    raise KeyError(f"Missing error column for {name}")
                out[f"{name}.error.smooth"] = (
                    out[f"{name}.error"].rolling(N_ROLLING, center=True, min_periods=N_ROLLING // 2).median()
                )
                all_chunks.append(out)
    return all_chunks


def merge_spectra(
    spectra: dict[str, pd.DataFrame],
    planet: str | None,
    frame: str = "planet",
    chunk_gap: float = 1000,
) -> pd.DataFrame:
    """Velocity-correct, chunk and merge {observation label: preprocessed spectrum}."""
    if planet is not None and planet.strip().lower() != "none":
        velocity_correction(spectra, planet.strip(), frame)
    else:
        log.warning("No planet given: wavelengths are not velocity-corrected.")
    wl_min = min(s["wavelength"].min() for s in spectra.values())
    wl_max = max(s["wavelength"].max() for s in spectra.values())
    log.info("Wavelength range: %.1f to %.1f nm", wl_min, wl_max)
    chunks = split_into_chunks(spectra, chunk_gap)
    log.info("Split all spectra into %d chunks", len(chunks))
    return pd.concat(chunks, axis=1)


def merged_path(spectra_dir: str | Path, csv_name: str, suffix: str = ".parquet") -> Path:
    """Path of the merged table for per-night file ``csv_name`` in ``spectra_dir``."""
    return Path(spectra_dir) / csv_name.replace(".csv", f"_allspectra{suffix}")


def merge_folder(
    spectra_dir: str | Path,
    csv_name: str,
    planet: str | None,
    frame: str = "planet",
    chunk_gap: float = 1000,
    write_csv: bool = False,
    observations: list[str] | None = None,
) -> Path:
    """Merge <spectra_dir>/<night>/<csv_name> over the nights (default: every 20* folder); returns the parquet path."""
    if not csv_name.endswith(".csv"):
        raise ValueError(f"{csv_name}: expected a .csv (output of preprocess)")
    if observations is None:
        folders = observation_folders(spectra_dir)
    else:
        folders = [Path(spectra_dir) / o for o in sorted(observations)]
    if not folders:
        raise FileNotFoundError(f"No observation folders (20*) in {spectra_dir}")
    missing = [f.name for f in folders if not (f / csv_name).exists()]
    if missing:
        raise FileNotFoundError(f"{csv_name} missing in {', '.join(missing)}")
    log.info("Merging %s from %d observations", csv_name, len(folders))
    spectra = {f.name: pd.read_csv(f / csv_name) for f in folders}
    merged = merge_spectra(spectra, planet, frame, chunk_gap)
    out = merged_path(spectra_dir, csv_name)
    merged.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    if write_csv:
        merged.to_csv(merged_path(spectra_dir, csv_name, ".csv"), index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry: merge one preprocessed file name over all night folders of a spectra folder."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spectra_dir", help="folder holding one <date>_<setting>/ folder per observation")
    p.add_argument("csv_name", help="preprocessed file name to merge, e.g. postavg_..._preprocessed.csv")
    p.add_argument("--planet", default="bet Pic b", help="NASA Exoplanet Archive name, or None")
    p.add_argument("--frame", choices=("planet", "system"), default="planet")
    p.add_argument("--chunk-gap", type=float, default=1000)
    p.add_argument("--csv", action="store_true", help="also write the merged table as csv")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("wrote %s", merge_folder(a.spectra_dir, a.csv_name, a.planet, a.frame, a.chunk_gap, a.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
