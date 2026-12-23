"""Row-by-row weighted CCFs and the all-rows detection map.

Entry point :func:`run_ccf_map`. The CCF of each row is ``run_weighted_ccf``
from ``scripts/weighted_ccf_refactored.py``.

Input: the merged row-aware table (``..._allspectra.parquet``) whose columns
look like ``2022-04-11_M4368_row-35_1.flux``. Each row gets its own CCF, with the
mirrored row (about ``center_row``) as its anti spectrum.

Output folder: detection_map.npz, detection_map.png, detection_map_summary.csv,
logs/ (one per row); row_inputs/ and row_results/ CSVs are removed after a
successful run unless keep_csv is set.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ._paths import ANALYSIS, SCRIPTS  # noqa: E402

for _p in (SCRIPTS, ANALYSIS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from weighted_ccf_refactored import compute_errors, peak_kms, run_weighted_ccf  # noqa: E402

from sothis.config import MAP_WEIGHTS  # noqa: E402

# Example: 2024-09-19_M4368_row10_1.flux.no_baseline
_ROW_COLUMN_RE = re.compile(
    r"^(?P<observation>.+)_row(?P<row>[^_]+)_(?P<chunk>\d+)\.(?P<field>.+)$"
)

# Worker-local objects are initialised once per process.
_WORKER: dict[str, Any] = {}
PIXEL_SCALE_ARCSEC = 0.056


def parse_model_metadata(model_path: Path) -> tuple[list[str], str, bool]:
    """Read planet/species/VMR from the same model filename convention as the CCF code."""
    tokens = model_path.stem.split("_")
    species_token = next((token for token in tokens if token.startswith("species-")), None)
    vmr_token = next((token for token in tokens if token.startswith("vmr-")), None)
    if species_token is None or vmr_token is None:
        raise ValueError(
            "Could not extract species and VMR from model filename. Expected "
            "tokens such as 'species-H2O' and 'vmr-1.00e-04'."
        )

    species = species_token.removeprefix("species-").split("-")
    vmr = vmr_token.removeprefix("vmr-")
    exotic_mol = not ("H2O" in species or "CO" in species)

    return species, vmr, exotic_mol


def read_table(path: Path) -> pd.DataFrame:
    """Read supported input tables based on their extension."""
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format {path.suffix!r}; use CSV or Parquet.")


def safe_filename(text: str) -> str:
    """Make a row identifier safe for use in a filename."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("._")
    return safe or "unknown"


def row_sort_key(row_id: str) -> tuple[int, float | str]:
    """Sort numeric row identifiers numerically, and other IDs afterwards."""
    try:
        return (0, float(row_id))
    except (TypeError, ValueError):
        return (1, str(row_id))


def write_row_csvs(table: pd.DataFrame, destination: Path) -> dict[str, Path]:
    """Split a wide row-aware table into one CSV per extracted row.

    The ``_row<id>`` token is removed from each chunk label so the CCF
    code receives its expected ``<observation>_<chunk>.<field>`` labels.
    """
    destination.mkdir(parents=True, exist_ok=True)
    columns_by_row: dict[str, list[tuple[str, str]]] = {}
    unmatched_flux_columns: list[str] = []

    for column in map(str, table.columns):
        match = _ROW_COLUMN_RE.match(column)
        if match:
            row_id = match.group("row")
            legacy_label = f"{match.group('observation')}_{match.group('chunk')}"
            restored_name = f"{legacy_label}.{match.group('field')}"
            columns_by_row.setdefault(row_id, []).append((column, restored_name))
        elif column.endswith(".flux"):
            unmatched_flux_columns.append(column)

    if unmatched_flux_columns:
        examples = ", ".join(repr(col) for col in unmatched_flux_columns[:5])
        raise ValueError(
            "Some '.flux' columns do not match the expected row-aware naming "
            f"pattern. Examples: {examples}. Expected names like "
            "'2024-09-19_M4368_row10_1.flux'."
        )
    if not columns_by_row:
        raise ValueError(
            "No row-labelled spectral columns were found. Expected names such "
            "as '2024-09-19_M4368_row10_1.wavelength'."
        )

    paths: dict[str, Path] = {}
    for row_id in sorted(columns_by_row, key=row_sort_key):
        pairs = columns_by_row[row_id]
        original_names = [old for old, _ in pairs]
        restored_names = [new for _, new in pairs]
        row_table = table.loc[:, original_names].copy()
        row_table.columns = restored_names
        row_path = destination / f"row_{safe_filename(row_id)}.csv"
        row_table.to_csv(row_path, index=False)
        paths[row_id] = row_path

    return paths


def _source_fingerprint(path: Path) -> dict[str, Any]:
    """Return a lightweight fingerprint for checking whether row CSVs are current."""
    stat = path.resolve().stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def find_existing_row_csvs(directory: Path) -> dict[str, Path]:
    """Find and lightly validate row-input CSVs already present in a directory.

    This is a fallback for row files created before the manifest was introduced.
    Without a manifest, completeness and correspondence to the current source
    cannot be proven; the caller reports that limitation to the user.
    """
    paths: dict[str, Path] = {}
    for path in sorted(directory.glob("row_*.csv")):
        row_id = path.stem.removeprefix("row_")
        if not row_id:
            continue
        # Validate the header without loading the full row spectrum into memory.
        try:
            columns = pd.read_csv(path, nrows=0).columns
        except Exception as exc:
            raise ValueError(f"Could not read existing row CSV {path}: {exc}") from exc
        if not any(str(column).endswith(".flux") for column in columns) or not any(
            str(column).endswith(".wavelength") for column in columns
        ):
            raise ValueError(
                f"Existing file {path} does not look like a row-input CSV "
                "(expected '.wavelength' and '.flux' columns)."
            )
        paths[row_id] = path
    return paths


def get_or_create_row_csvs(
    source_path: Path, destination: Path, *, label: str = "input"
) -> tuple[dict[str, Path], list[Path], Path | None, bool]:
    """Reuse valid per-row CSVs, otherwise split the merged source table.

    Returns
    -------
    row_paths
        Mapping from row ID to its row-input CSV.
    created_paths
        Row CSVs created during this invocation (used for safe cleanup).
    manifest_path
        Manifest written for newly split files, or reused from a previous run.
    reused
        True when existing row CSVs were reused instead of split again.

    A manifest records the source path, size, modification time, and row/file
    mapping. If a matching manifest exists and every listed file is present,
    the source table is not read at all. Pre-existing files without a manifest
    are also reused, as requested, but their provenance/completeness cannot be
    verified automatically.
    """
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "_row_inputs_manifest.json"
    fingerprint = _source_fingerprint(source_path)

    previously_managed_filenames: set[str] = set()
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}
        previously_managed_filenames = {
            str(filename) for filename in manifest.get("rows", {}).values()
        }

        if manifest.get("source") == fingerprint:
            recorded_rows = manifest.get("rows", {})
            recorded_paths = {
                str(row_id): destination / str(filename)
                for row_id, filename in recorded_rows.items()
            }
            if recorded_paths and all(path.is_file() for path in recorded_paths.values()):
                print(
                    f"Reusing {len(recorded_paths)} existing {label} row CSVs "
                    f"from {destination}; source matches the manifest, skipping splitting."
                )
                return recorded_paths, [], manifest_path, True

        print(
            f"Existing {label} row CSV manifest is missing, stale, or incomplete; "
            "recreating row inputs from the source table."
        )
    else:
        existing_paths = find_existing_row_csvs(destination)
        if existing_paths:
            print(
                f"Found {len(existing_paths)} existing {label} row CSVs in {destination}; "
                "skipping splitting and reusing them. WARNING: there is no manifest, "
                "so their completeness and match to the current source cannot be verified. "
                "Remove these CSVs to force regeneration if you are unsure."
            )
            return existing_paths, [], None, True

    source_table = read_table(source_path)
    row_paths = write_row_csvs(source_table, destination)
    del source_table
    if not row_paths:
        raise ValueError(f"No row CSVs were generated from {source_path}.")

    # If a previous manifest owned row files that no longer exist in this input,
    # remove those stale files so they cannot be mistaken for current row inputs.
    current_filenames = {path.name for path in row_paths.values()}
    for stale_filename in previously_managed_filenames - current_filenames:
        stale_path = destination / stale_filename
        if stale_path.suffix.lower() == ".csv" and stale_path.name.startswith("row_"):
            try:
                stale_path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"WARNING: could not remove stale row input {stale_path}: {exc}")

    manifest = {
        "source": fingerprint,
        "rows": {row_id: path.name for row_id, path in row_paths.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Split {label} into {len(row_paths)} row CSVs in {destination}.")
    return row_paths, list(row_paths.values()), manifest_path, False


FAKE_PLANET = 0.28  # strength of the fake planet, in units of the model (about that of beta Pic b)


def _initialise_worker(
    model_path: str,
    planet: str,
    species: list[str],
    vmr: str,
    exotic_mol: bool,
    rv_min: float,
    velocities: np.ndarray,
    err_weight: bool,
    anti_snr: bool,
    subtract: list[float],
    reference_weights_path: str | None,
    results_dir: str,
    frame: str = "planet",
    map_weights: str = "equal",
) -> None:
    """Load large, read-only inputs once in each worker process."""
    global _WORKER
    _WORKER = {
        "model_path": model_path,
        "model": pd.read_csv(model_path),
        "planet": planet,
        "species": species,
        "vmr": vmr,
        "exotic_mol": exotic_mol,
        "rv_min": rv_min,
        "velocities": np.asarray(velocities, dtype=float),
        "err_weight": err_weight,
        "anti_snr": anti_snr,
        "subtract": subtract,
        "reference_weights": None,
        "results_dir": Path(results_dir),
        "frame": frame,
        "map_weights": map_weights,
    }

    if reference_weights_path:
        _WORKER["reference_weights"] = pd.read_csv(
            reference_weights_path,
            index_col=0,
            sep=" ",
        )


def _fake_planet_response(spectra: pd.DataFrame, w_dict: dict[str, Any], suffix: str) -> dict[str, float]:
    """How much the CCF of each observation of one row rises when a fake planet is added at 0 km/s."""
    model = _WORKER["model"]
    contrast = model["flux"] / model["stellar_flux"] if "stellar_flux" in model else model["flux.no_baseline"]
    with_planet = spectra.copy()
    for column in spectra.columns:
        if column.endswith(".flux"):
            planet = FAKE_PLANET * np.interp(spectra[column.removesuffix("flux") + "wavelength"], model["wavelength"], contrast)
            with_planet[column] = spectra[column] + planet
            if column + ".no_baseline" in spectra:
                with_planet[column + ".no_baseline"] = spectra[column + ".no_baseline"] + planet
    fake = run_weighted_ccf(
        spectra=with_planet, model=model, planet=_WORKER["planet"], species=_WORKER["species"], vmr=_WORKER["vmr"],
        exotic_mol=_WORKER["exotic_mol"], model_path=_WORKER["model_path"], rv_min=_WORKER["rv_min"],
        velocities=_WORKER["velocities"], err_weight=_WORKER["err_weight"], anti_snr=False,
        subtract=_WORKER["subtract"], anti_spectra=None, reference_weights=_WORKER["reference_weights"],
        frame=_WORKER["frame"],
    )["w_dict"]
    centre = np.abs(_WORKER["velocities"]) <= max(2, np.abs(_WORKER["velocities"]).min())
    return {k.removesuffix(suffix): float(np.mean((np.asarray(fake[k], float) - np.asarray(v, float))[centre]))
            for k, v in w_dict.items() if k.endswith(suffix) and k in fake}


def _process_row(job: tuple[str, str, str | None, str]) -> dict[str, Any]:
    """Process one row; write row-level output/log and return map arrays."""
    row_id, row_csv_path, anti_csv_path, log_path = job
    row_path = Path(row_csv_path)
    log_file = Path(log_path)
    result_path = Path(_WORKER["results_dir"]) / f"ccf_row_{safe_filename(row_id)}.csv"

    try:
        with log_file.open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                spectra = pd.read_csv(row_path)
                if _WORKER["map_weights"] == "likelihood":
                    from sothis.analysis.likelihood_map import row_sums

                    labels = [c.removesuffix(".flux") for c in spectra.columns if c.endswith(".flux")]
                    # the S/N needs the mirror row, so it is worked out once all rows are done
                    return {"row": row_id, "status": "ok", "velocity": _WORKER["velocities"],
                            "sums": row_sums(spectra, compute_errors(spectra, labels), _WORKER["model"],
                                             _WORKER["velocities"]),
                            "result_path": str(result_path), "log_path": str(log_file), "error": ""}
                anti_spectra = None
                if _WORKER["anti_snr"] and not _WORKER["exotic_mol"]:
                    # When no distinct anti input was supplied, preserve the
                    # old CLI's behaviour of using the same input table.
                    anti_spectra = (
                        pd.read_csv(anti_csv_path)
                        if anti_csv_path is not None
                        else spectra.copy(deep=True)
                    )

                result = run_weighted_ccf(
                    spectra=spectra,
                    model=_WORKER["model"],
                    planet=_WORKER["planet"],
                    species=_WORKER["species"],
                    vmr=_WORKER["vmr"],
                    exotic_mol=_WORKER["exotic_mol"],
                    model_path=_WORKER["model_path"],
                    rv_min=_WORKER["rv_min"],
                    velocities=_WORKER["velocities"],
                    err_weight=_WORKER["err_weight"],
                    anti_snr=_WORKER["anti_snr"],
                    subtract=_WORKER["subtract"],
                    anti_spectra=anti_spectra,
                    reference_weights=_WORKER["reference_weights"],
                    frame=_WORKER["frame"],
                )

                ccf_df = result["ccf_df"].copy()
                noise_sigma = result.get("noise_sigma")
                if noise_sigma is not None and np.isfinite(noise_sigma) and noise_sigma != 0:
                    ccf_df["snr"] = ccf_df["ccf"].to_numpy() / noise_sigma
                else:
                    ccf_df["snr"] = np.nan
                ccf_df.insert(0, "row", row_id)
                ccf_df.to_csv(result_path, index=False)

                w_dict, anti_w_dict = result["w_dict"], result.get("anti_w_dict") or {}
                suffix = ".chunk_ccfs"
                response = _fake_planet_response(spectra, w_dict, suffix) if _WORKER["map_weights"] == "sensitivity" else {}
                return {
                    "row": row_id,
                    "status": "ok",
                    "setting_ccfs": {k.removesuffix(suffix): np.asarray(v, float)
                                     for k, v in w_dict.items() if k.endswith(suffix)},
                    "anti_setting_ccfs": {k.removesuffix(suffix): np.asarray(v, float)
                                          for k, v in anti_w_dict.items() if k.endswith(suffix)},
                    "response": response,
                    "velocity": np.asarray(result["velocity"], dtype=float),
                    "ccf": np.asarray(result["ccf"], dtype=float),
                    "snr_curve": ccf_df["snr"].to_numpy(dtype=float),
                    "ccf_snr": result.get("ccf_snr"),
                    "anti_ccf_snr": result.get("anti_ccf_snr"),
                    "ccf_peak": result.get("ccf_peak"),
                    "noise_sigma": noise_sigma,
                    "result_path": str(result_path),
                    "log_path": str(log_file),
                    "error": "",
                }

    except Exception as exc:
        # The worker fails only this row; other rows can still complete.
        with log_file.open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        return {
            "row": row_id,
            "status": "failed",
            "velocity": None,
            "ccf": None,
            "snr_curve": None,
            "ccf_snr": np.nan,
            "anti_ccf_snr": np.nan,
            "ccf_peak": np.nan,
            "noise_sigma": np.nan,
            "result_path": "",
            "log_path": str(log_file),
            "error": f"{type(exc).__name__}: {exc}",
        }


def combine_settings_equally(results: list[dict[str, Any]], anti_snr: bool, sensitivity: bool = False) -> dict[str, float]:
    """Recombine the settings of every row with the SAME weights in all rows; returns the weights.

    Each observation (date + setting) gets 1 / its noise, so all of them count
    equally: the noise is the scatter of its CCF away from the peak, median over the
    rows. Weights from a row's own S/N (``map_weights: snr``) favour, in every
    row, the observations with the highest peak there, which raises noise peaks too.
    With ``sensitivity`` (``map_weights: sensitivity``) the weight is response / noise^2 instead:
    the response is how much a fake planet raises the CCF, median over the rows.
    The results are updated in place; with a single observation nothing changes.
    """
    ok = [r for r in results if r["status"] == "ok" and len(r["setting_ccfs"]) > 1]
    if not ok:
        return {}
    velocity = ok[0]["velocity"]
    inside = np.abs(velocity) <= peak_kms
    outside = np.abs(velocity) > peak_kms + 30
    scatter: dict[str, list[float]] = {}
    for r in ok:
        for setting, ccf in r["setting_ccfs"].items():
            s = ccf[outside].std()
            if np.isfinite(s) and s > 0:
                scatter.setdefault(setting, []).append(s)
    weights = {setting: 1 / float(np.median(s)) for setting, s in scatter.items()}
    if sensitivity:
        response = {s: np.median([r["response"][s] for r in ok if np.isfinite(r["response"].get(s, np.nan))] or [0])
                    for s in weights}
        weights = {s: float(max(response[s], 0)) * w ** 2 for s, w in weights.items()}
    total = sum(weights.values())
    if not total > 0:
        raise RuntimeError("map_weights: sensitivity: no observation responds to the fake planet")
    weights = {setting: w / total for setting, w in sorted(weights.items())}

    def combined(ccfs: dict[str, np.ndarray]) -> np.ndarray:
        parts = [weights[s] * c for s, c in ccfs.items() if s in weights and np.isfinite(c).all()]
        return np.sum(parts, axis=0) if parts else np.full(len(velocity), np.nan)

    for r in ok:
        ccf = combined(r["setting_ccfs"])
        anti = combined(r["anti_setting_ccfs"]) if anti_snr else ccf
        sigma = anti[outside].std()
        peak = ccf[inside].max() if ccf[inside].max() > abs(ccf[inside].min()) else ccf[inside].min()
        usable = np.isfinite(sigma) and sigma > 0
        r["ccf"] = ccf
        r["noise_sigma"] = sigma
        r["snr_curve"] = ccf / sigma if usable else np.full(len(velocity), np.nan)
        r["ccf_peak"] = peak
        r["ccf_snr"] = peak / sigma if usable else np.nan
        r["anti_ccf_snr"] = anti[inside].max() / sigma if usable and anti_snr else np.nan
        table = pd.DataFrame({"row": r["row"], "velocity": velocity, "ccf": ccf})
        if anti_snr:
            table["anti_ccf"] = anti
        table["snr"] = r["snr_curve"]
        table.to_csv(r["result_path"], index=False)
    return weights


def cleanup_generated_csvs(paths: list[Path]) -> list[Path]:
    """Delete only the CSV files explicitly generated by this run.

    The source merged table, model, reference-weight file, and any unrelated
    CSVs are never discovered by globbing and therefore cannot be deleted by
    this cleanup routine.

    Parameters
    ----------
    paths
        Exact paths to generated row-input, row-result, and summary CSV files.

    Returns
    -------
    list[Path]
        Paths that were successfully deleted.
    """
    deleted: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.suffix.lower() != ".csv" or not path.is_file():
            continue
        try:
            path.unlink()
            deleted.append(path)
        except OSError as exc:
            print(f"WARNING: could not delete generated CSV {path}: {exc}")
    return deleted


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Calculate pcolormesh cell edges from monotonically increasing centres."""
    centres = np.asarray(centres, dtype=float)
    if centres.size == 0:
        raise ValueError("Cannot calculate edges for an empty coordinate array.")
    if centres.size == 1:
        return np.array([centres[0] - 0.5, centres[0] + 0.5])
    midpoints = (centres[:-1] + centres[1:]) / 2
    first = centres[0] - (midpoints[0] - centres[0])
    last = centres[-1] + (centres[-1] - midpoints[-1])
    return np.concatenate(([first], midpoints, [last]))


def make_spatial_axis(
    row_ids: list[str],
    pixel_scale_arcsec: float | None,
    center_row: float | None,
) -> tuple[np.ndarray, str, list[str] | None]:
    """Return y-axis coordinates, label, and optional categorical tick labels."""
    numeric_rows: list[float] = []
    all_numeric = True
    for row_id in row_ids:
        try:
            numeric_rows.append(float(row_id))
        except ValueError:
            all_numeric = False
            break

    if pixel_scale_arcsec is not None or center_row is not None:
        if pixel_scale_arcsec is None or center_row is None:
            raise ValueError(
                "Provide both --pixel-scale-arcsec and --center-row, or neither."
            )
        if not all_numeric:
            raise ValueError(
                "Angular spatial calibration requires numeric row IDs."
            )
        y = (np.asarray(numeric_rows) - center_row) * pixel_scale_arcsec
        return y, "Spatial offset from reference row [arcsec]", None

    if all_numeric:
        return np.asarray(numeric_rows), "Extracted detector row", None

    y = np.arange(len(row_ids), dtype=float)
    return y, "Extracted row", row_ids


def input_dates(input_path: Path) -> list[str]:
    """Observation dates (<date> of each <date>_<setting> column label) in a merged table."""
    if input_path.suffix.lower() in {".parquet", ".pq"}:
        import pyarrow.parquet as pq
        names = pq.read_schema(input_path).names
    else:
        names = list(pd.read_csv(input_path, nrows=0).columns)
    return sorted({n.split("_")[0] for n in names if re.match(r"\d{4}-\d{2}-\d{2}_", n)})


def expected_position(planet: str, dates: list[str], frame: str,
                      wip_name: str | None = None) -> tuple[float | None, float | None, float | None]:
    """(velocity [km/s], separation [arcsec], telluric velocity [km/s]) for the map's guide lines.

    The telluric velocity is where Earth-frame lines (water!) land in this frame.

    Velocity: mean planet RV over the nights in the system frame, 0 in the planet
    frame. Separation: mean whereistheplanet separation, on the + side (the
    planet side of the all-rows files). None for what can't be computed.
    """
    v_exp = sep = v_tel = None
    if dates:
        try:
            if frame == "system":
                from ._paths import velocity_class
                Velocity = velocity_class()
                vels = [Velocity.get(planet, d) for d in dates]
                v_exp = float(np.mean([v["vrad_planet"] for v in vels]))
                v_tel = float(-np.mean([v["vrad_tot"] - v["vrad_planet"] for v in vels]))
            else:
                v_exp = 0.0
                v_tel = float(-np.mean([Velocity.get(planet, d)["vrad_tot"] for d in dates]))
            print(f"Telluric (Earth) rest frame in this map: {v_tel:.1f} km/s (grey line)")
        except Exception as exc:  # noqa: BLE001 - lines are optional
            print(f"Expected planet velocity not available ({exc})")
        try:
            extraction = Path(__file__).resolve().parents[1] / "extraction"
            if str(extraction) not in sys.path:
                sys.path.insert(0, str(extraction))
            from whereistheplanet.whereistheplanet.whereistheplanet import predict_planet
            from astropy.time import Time
            name = wip_name or planet.replace(" ", "").lower().replace("betpic", "betapic")
            np.random.seed(0)
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                seps = [float(predict_planet(name, Time(d))[2][0]) for d in dates]
            sep = float(np.mean(seps)) / 1000.0
        except Exception as exc:  # noqa: BLE001
            print(f"Expected planet separation not available ({exc})")
    print(f"Expected position of {planet}: velocity {v_exp} km/s, separation {sep} arcsec")
    return v_exp, sep, v_tel


def plot_detection_map(
    velocities: np.ndarray,
    row_ids: list[str],
    snr_map: np.ndarray,
    output_path: Path,
    *,
    pixel_scale_arcsec: float | None,
    center_row: float | None,
    title: str,
    show: bool,
    expected: tuple | None = None,
) -> None:
    """Plot velocity-dependent S/N across extracted rows.

    ``expected`` = (velocity [km/s], spatial offset [arcsec][, telluric velocity])
    of the planet: white dashed lines, telluric frame as a grey dotted line.
    """
    y, y_label, categorical_labels = make_spatial_axis(
        row_ids, pixel_scale_arcsec, center_row
    )
    order = np.argsort(y)
    y = y[order]
    snr_map = snr_map[order, :]
    sorted_row_ids = [row_ids[i] for i in order]

    finite = np.abs(snr_map[np.isfinite(snr_map)])
    if finite.size == 0:
        raise ValueError("No finite S/N values are available to plot.")
    vmax = float(np.max(finite))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(13, 7))
    mesh = ax.pcolormesh(
        cell_edges(velocities),
        cell_edges(y),
        snr_map,
        shading="flat",
        cmap="RdBu_r",
        norm=mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax),
        rasterized=True,
    )
    fig.colorbar(mesh, ax=ax, label="CCF S/N")
    ax.set_xlabel(r"Radial velocity [km s$^{-1}$]")
    ax.set_ylabel(y_label)
    ax.set_title(title)

    if expected is not None:
        v_exp, y_exp = expected[:2]
        v_tel = expected[2] if len(expected) > 2 else None
        if v_tel is not None and np.isfinite(v_tel):
            ax.axvline(v_tel, color="grey", ls=":", lw=1.2)
        if v_exp is not None and np.isfinite(v_exp):
            ax.axvline(v_exp, color="white", ls="--", lw=1)
        if y_exp is not None and np.isfinite(y_exp) and categorical_labels is None:
            ax.axhline(y_exp, color="white", ls="--", lw=1)

    if categorical_labels is not None:
        # Avoid overcrowding the axis if there are many rows.
        step = max(1, len(sorted_row_ids) // 15)
        tick_indices = np.arange(0, len(sorted_row_ids), step)
        ax.set_yticks(y[tick_indices])
        ax.set_yticklabels([sorted_row_ids[i] for i in tick_indices])

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def run_ccf_map(
    input_path: str | Path,
    model_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    planet: str = "bet Pic b",
    frame: str = "planet",
    wip_name: str | None = None,
    workers: int = 0,
    rv_min: float = 0.5,
    vel_linspace: tuple[int, int, int] = (-300, 300, 601),
    err_weight: bool = True,
    anti_snr: bool = True,
    subtract: list[float] | None = None,
    show: bool = False,
    keep_csv: bool = False,
    pixel_scale_arcsec: float = PIXEL_SCALE_ARCSEC,
    center_row: int = 0,
    map_weights: str = "equal",
) -> Path:
    """Compute the per-row CCFs and the detection map; returns the output folder.

    frame: velocity frame of the merged input. "system" (all-rows blind search:
    only barycentric + systemic removed) means no planet-RV shift of the stellar
    spectrum and no min_rv skipping inside run_weighted_ccf.
    output_dir: default ``<input folder>/ccf_map`` (as the script).
    map_weights: "equal" (every observation counts equally, same weights in all rows)
    or "snr" (each row weights the observations by its own S/N squared, as the planet CCFs)
    or "sensitivity" (weight = response to a fake planet / noise^2, the same in all rows; takes twice as long)
    or "likelihood" (every pixel counts by its own noise, see likelihood_map.py; system frame only;
    err_weight and rv_min are not used, the noise is always the mirror row's).
    """
    input_path = Path(input_path)
    model_path = Path(model_path)
    subtract = list(subtract or [])
    if frame not in ("planet", "system"):
        raise ValueError(f"frame must be 'planet' or 'system', not {frame!r}")
    if map_weights not in MAP_WEIGHTS:
        raise ValueError(f"map_weights must be one of {', '.join(MAP_WEIGHTS)}, not {map_weights!r}")
    if map_weights == "likelihood" and (frame != "system" or not anti_snr):
        raise ValueError("map_weights: likelihood needs all_rows_frame: system and anti_SNR: true")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input table not found: {input_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not 0 <= rv_min <= 1:
        raise ValueError(f"min_rv must be between 0 and 1; got {rv_min}.")
    if input_path.suffix.lower() not in {".parquet", ".pq", ".csv"}:
        raise ValueError("input must be a row-aware CSV or Parquet file.")

    species, vmr, exotic_mol = parse_model_metadata(model_path)
    species_name = "-".join(species)
    velocities = np.linspace(*[int(x) for x in vel_linspace])
    # As in the script: reference weights for exotic species are not used per row (yet).
    exotic_mol = False

    output_dir = Path(output_dir) if output_dir is not None else input_path.parent / "ccf_map"
    row_input_dir = output_dir / "row_inputs"
    anti_row_input_dir = output_dir / "anti_row_inputs"
    row_results_dir = output_dir / "row_results"
    logs_dir = output_dir / "logs"
    for folder in (output_dir, row_input_dir, anti_row_input_dir, row_results_dir, logs_dir):
        folder.mkdir(parents=True, exist_ok=True)

    print(f"Input: {input_path}")
    print(f"Model: {model_path}")
    print(f"Planet: {planet}; species: {species_name}; VMR: {vmr}; velocity frame: {frame}")
    row_csvs, created_row_csvs, row_manifest, _ = get_or_create_row_csvs(
        input_path, row_input_dir, label="input"
    )
    if not row_csvs:
        raise ValueError(f"No row CSVs are available in {row_input_dir}.")

    reference_weights_path: Path | None = None
    if exotic_mol or subtract:
        candidate = input_path.parent / "weights" / "w_dict_ref_H2O.csv"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Reference weights are required for this model/options but were not found: {candidate}"
            )
        reference_weights_path = candidate.resolve()

    # Each row's anti spectrum is its mirror about center_row (the star).
    anti_csvs: dict[str, Path] = {}
    if anti_snr:
        by_detector_row = {int(float(row_id)): path for row_id, path in row_csvs.items()}
        for row_id in row_csvs:
            target_row = int(float(row_id))
            anti_row = 2 * center_row - target_row
            if anti_row == target_row or anti_row not in by_detector_row:
                continue
            anti_csvs[row_id] = by_detector_row[anti_row]
        without = sorted((r for r in row_csvs if r not in anti_csvs), key=row_sort_key)
        if without:
            print(
                f"NOTE: {len(without)} row(s) have no mirror row (about the star row {center_row:g}): {without}. "
                "For them the row itself is used as its own 'anti' spectrum, so their noise estimate and anti S/N are NOT independent "
                "and not directly comparable with the other rows."
            )

    available_cpus = os.cpu_count() or 1
    workers = workers if workers != 0 else max(1, available_cpus - 1)
    if workers < 0:
        raise ValueError("workers must be more than 0.")
    workers = min(workers, len(row_csvs))
    print(f"Starting {len(row_csvs)} rows using {workers} worker(s) ({available_cpus} logical CPU(s) detected).")
    print(f"Each row's logs will be written to: {logs_dir}")

    jobs = [
        (row_id, str(row_path), str(anti_csvs[row_id]) if row_id in anti_csvs else None,
         str(logs_dir / f"row_{safe_filename(row_id)}.log"))
        for row_id, row_path in row_csvs.items()
    ]

    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    with ctx.Pool(
        processes=workers,
        initializer=_initialise_worker,
        initargs=(
            str(model_path), planet, species, vmr, exotic_mol, rv_min, velocities,
            err_weight, anti_snr, subtract,
            str(reference_weights_path) if reference_weights_path else None,
            str(row_results_dir), frame, map_weights,
        ),
    ) as pool:
        for completed, result in enumerate(pool.imap_unordered(_process_row, jobs), start=1):
            results.append(result)
            if result["status"] == "ok":
                note = f"S/N={result['ccf_snr']} " if map_weights == "snr" else ""
                print(f"[{completed}/{len(jobs)}] row {result['row']}: {note}(completed)")
            else:
                print(f"[{completed}/{len(jobs)}] row {result['row']}: FAILED - "
                      f"{result['error']} (log: {result['log_path']})")

    if map_weights == "likelihood":
        from sothis.analysis.likelihood_map import finish_rows

        by_path = {path: row_id for row_id, path in row_csvs.items()}
        finish_rows(results, {row_id: by_path[path] for row_id, path in anti_csvs.items()}, peak_kms)
    if map_weights in ("equal", "sensitivity"):
        weights = combine_settings_equally(results, anti_snr, map_weights == "sensitivity")
        if weights:
            print("Weights of the observations, the same in every row: "
                  + ", ".join(f"{s} {w:.3f}" for s, w in weights.items()))

    results_by_row = {str(r["row"]): r for r in results}
    ordered_row_ids = sorted(row_csvs, key=row_sort_key)
    successful = [results_by_row[r] for r in ordered_row_ids if results_by_row[r]["status"] == "ok"]

    summary_path = output_dir / "detection_map_summary.csv"
    pd.DataFrame([
        {k: results_by_row[r][k] if k != "row" else r for k in
         ("row", "status", "ccf_snr", "anti_ccf_snr", "ccf_peak", "noise_sigma")}
        | {"result_file": results_by_row[r]["result_path"], "log_file": results_by_row[r]["log_path"],
           "error": results_by_row[r]["error"]}
        for r in ordered_row_ids
    ]).to_csv(summary_path, index=False)
    print(f"Saved row summary: {summary_path}")

    if not successful:
        raise RuntimeError(f"Every row failed. See worker logs in {logs_dir}; no detection map was created.")

    reference_velocity = successful[0]["velocity"]
    for result in successful[1:]:
        if not np.allclose(result["velocity"], reference_velocity, rtol=0, atol=1e-10):
            raise ValueError(f"Velocity grid differs between rows; cannot assemble the map (row {result['row']}).")

    n = len(ordered_row_ids)
    snr_map = np.full((n, len(reference_velocity)), np.nan, dtype=float)
    ccf_map = np.full_like(snr_map, np.nan)
    row_snr = np.full(n, np.nan, dtype=float)
    row_anti_snr = np.full(n, np.nan, dtype=float)
    row_noise = np.full(n, np.nan, dtype=float)
    for i, row_id in enumerate(ordered_row_ids):
        result = results_by_row[row_id]
        if result["status"] != "ok":
            continue
        snr_map[i, :] = result["snr_curve"]
        ccf_map[i, :] = result["ccf"]
        row_snr[i] = result["ccf_snr"] if result["ccf_snr"] is not None else np.nan
        row_anti_snr[i] = result["anti_ccf_snr"] if result["anti_ccf_snr"] is not None else np.nan
        row_noise[i] = result["noise_sigma"] if result["noise_sigma"] is not None else np.nan

    center_row_for_plot = float(center_row)
    scale_for_plot = None if pixel_scale_arcsec == 0 else float(pixel_scale_arcsec)
    spatial_axis, spatial_label, _ = make_spatial_axis(
        ordered_row_ids, scale_for_plot, center_row_for_plot if scale_for_plot is not None else None,
    )
    map_data_path = output_dir / "detection_map.npz"
    np.savez_compressed(
        map_data_path,
        row_ids=np.asarray(ordered_row_ids, dtype=str),
        spatial_axis=spatial_axis,
        spatial_axis_label=np.asarray(spatial_label),
        velocity=reference_velocity,
        snr_map=snr_map,
        ccf_map=ccf_map,
        row_snr=row_snr,
        row_anti_ccf_snr=row_anti_snr,
        noise_sigma=row_noise,
    )
    print(f"Saved numerical map arrays: {map_data_path}")

    plot_path = output_dir / "detection_map.png"
    frame_note = "" if frame == "planet" else " (system frame)"
    plot_detection_map(
        reference_velocity, ordered_row_ids, snr_map, plot_path,
        pixel_scale_arcsec=scale_for_plot,
        center_row=center_row_for_plot if scale_for_plot is not None else None,
        title=f"CCF detection map — {species_name}, VMR={vmr}, planet {planet}{frame_note}",
        show=show,
        expected=expected_position(planet, input_dates(input_path), frame, wip_name),
    )
    print(f"Saved detection map plot: {plot_path}")

    if not keep_csv:
        # Delete only CSVs created by this run (the summary is kept). Reused
        # row inputs from an earlier run stay for the next run.
        generated = list(created_row_csvs) + [Path(r["result_path"]) for r in results if r.get("result_path")]
        print(f"Cleaned up {len(cleanup_generated_csvs(generated))} generated CSV file(s).")
        summary = pd.read_csv(summary_path)
        summary["result_file"] = ""  # the per-row CCF csvs were just removed
        summary.to_csv(summary_path, index=False)
        if created_row_csvs and row_manifest is not None:
            try:
                row_manifest.unlink(missing_ok=True)
            except OSError as exc:
                print(f"WARNING: could not delete row-input manifest {row_manifest}: {exc}")
        for folder in (row_input_dir, anti_row_input_dir, row_results_dir):
            try:
                folder.rmdir()
            except OSError:
                pass

    print(f"Completed: {len(successful)}/{n} rows succeeded. Outputs are in: {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    """Command-line entry: ``python -m sothis.analysis.ccf_map <merged.parquet> <model.csv> [options]``."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="merged row-aware table (..._allspectra.parquet)")
    p.add_argument("model", help="petitRADTRANS model csv (prt-flux_..._species-X_vmr-Y_...csv)")
    p.add_argument("--output-dir")
    p.add_argument("--planet", default="bet Pic b")
    p.add_argument("--frame", choices=("planet", "system"), default="planet")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--min-rv", type=float, default=0.5)
    p.add_argument("--vel-linspace", type=int, nargs=3, default=(-300, 300, 601))
    p.add_argument("--no-err-weight", action="store_true")
    p.add_argument("--no-anti-snr", action="store_true")
    p.add_argument("--keep-csv", action="store_true")
    p.add_argument("--pixel-scale-arcsec", type=float, default=PIXEL_SCALE_ARCSEC)
    p.add_argument("--center-row", type=int, default=0)
    p.add_argument("--show", action="store_true")
    a = p.parse_args(argv)
    run_ccf_map(a.input, a.model, a.output_dir, planet=a.planet, frame=a.frame, workers=a.workers,
                rv_min=a.min_rv, vel_linspace=tuple(a.vel_linspace), err_weight=not a.no_err_weight,
                anti_snr=not a.no_anti_snr, show=a.show, keep_csv=a.keep_csv,
                pixel_scale_arcsec=a.pixel_scale_arcsec, center_row=a.center_row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
