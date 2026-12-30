"""Opacity tables for BeAR, made from the petitRADTRANS files the CCF templates use.

BeAR reads one binary file per pressure and temperature and a list of wavenumbers.
Its own source of tables (HELIOS-K/DACE) is large and a different set of line
lists, so SOTHIS rewrites petitRADTRANS's line-by-line files instead: template
and retrieval then use the same line lists. Radiative transfer treats every
wavenumber on its own, so only those near the data are written, as one grid with
gaps.

Units: line cross-sections are cm2 per molecule in both codes. petitRADTRANS's
collision-induced absorption is in cm-1 amagat-2, BeAR wants cm5.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LINES = "opacities/lines/line_by_line"
CIA = "opacities/continuum/collision_induced_absorptions"
LOSCHMIDT = 2.686780111e19  # molecules per cm3 in one amagat
CIA_PAIRS = {"CIA-H2-H2": "H2--H2", "CIA-H2-He": "H2--He"}
CLOUD_CROSS_SECTION = 1e-18  # cm2 at CLOUD_WAVELENGTH; the "abundance" of the cloud is scaled to it
CLOUD_WAVELENGTH = 2500.0  # nm
# The cloud runs as made-up gases, one per slope of ln(opacity) against ln(wavelength); 0 is the grey cloud. See
# forward.py. The names mean nothing: BeAR only takes them from its own list, and bear_symbols never uses these.
CLOUD_GASES = dict(zip(np.arange(0, -4.1, -0.5).tolist(), ("Ti+", "Si", "Mg", "SiO2", "CS2", "SH", "N2", "C", "O")))


def input_data_path(path: str | Path | None = None) -> Path:
    """petitRADTRANS's ``input_data`` folder: ``path``, or the one in petitRADTRANS's own config file."""
    if path is None:
        import configparser

        ini = Path.home() / ".petitradtrans" / "petitradtrans_config_file.ini"
        config = configparser.ConfigParser()
        config.read(ini)
        path = config.get("Paths", "prt_input_data_path",
                          fallback=str(Path.home() / "petitRADTRANS" / "input_data"))
    path = Path(path).expanduser()
    if not (path / "opacities").is_dir():
        raise FileNotFoundError(f"{path} has no 'opacities' folder: set 'retrieve: opacities:' to the "
                                "input_data folder of petitRADTRANS")
    return path


def find_line_file(folder: Path, species: str, default: str | None = None) -> Path:
    """The line-by-line file of ``species``: ``H2O``, ``H2O__POKAZATEL`` or ``13C-16O__HITEMP``.

    Without an isotope the main one is taken (``CO`` -> ``12C-16O``), without a line list the only one there is.
    """
    name, _, source = species.partition("__")
    source = source or (default or "")
    files = sorted((folder / LINES).glob("*/*/*.xsec.petitRADTRANS.h5"))
    main = {"H2O": "1H2-16O", "CO": "12C-16O", "CH4": "12C-1H4", "NH3": "14N-1H3", "CO2": "12C-16O2",
            "H2S": "1H2-32S", "HCN": "1H-12C-14N", "PH3": "31P-1H3", "OH": "16O-1H", "SiO": "28Si-16O",
            "TiO": "48Ti-16O", "VO": "51V-16O", "HF": "1H-19F", "13CO": "13C-16O", "C2H2": "12C2-1H2",
            "FeH": "56Fe-1H", "O3": "16O3"}.get(name, name)
    found = [f for f in files if f.name.split("__")[0] == main and f"__{source}" in f.name]
    if len(found) == 1:
        return found[0]
    if not found:
        have = sorted({f.name.split(".R")[0] for f in files})
        raise FileNotFoundError(f"No line-by-line opacities for {species} in {folder / LINES}. There are: "
                                f"{', '.join(have) or 'none'}")
    raise ValueError(f"Several line lists for {species}: write one of "
                     f"{', '.join(name + '__' + f.name.split('__')[1].split('.R')[0] for f in found)}")


def bear_symbols(species: list[str]) -> dict[str, str]:
    """Name under which each species runs in BeAR.

    BeAR only accepts molecules from its own list. The name decides nothing but the
    molecular weight (the opacity comes from the file), so any other trace species
    borrows the name of a metal ion that is not used otherwise.
    """
    known = {"H2O", "CO", "CO2", "CH4", "HCN", "NH3", "C2H2", "H2S", "Na", "K", "TiO", "VO", "FeH", "OH", "SiO",
             "SO2", "HCl", "SiS", "MgH", "CaH", "CrH", "AlO", "TiH"}
    free = ["Fe+", "V+", "Cr+", "Co", "Ni", "Mn", "V", "Ti", "Ca", "Cr", "Fe", "ScH", "CH", "SiH", "CaO", "MgO"]
    out: dict[str, str] = {}
    for s in species:
        name = s.partition("__")[0]
        name = {"13CO": "13C16O", "13C-16O": "13C16O", "12C-16O": "CO", "1H2-16O": "H2O"}.get(name, name)
        out[s] = name if name in known | {"13C16O"} and name not in out.values() else free.pop(0)
    return out


def wavenumber_grid(line_file: Path, regions_nm: list[tuple[float, float]], sampling: int):
    """Indices into the file's grid and the wavenumbers [cm-1] inside ``regions_nm``, one point in ``sampling``."""
    import h5py

    with h5py.File(line_file, "r") as f:
        full = f["bin_edges"][:]
    keep = np.zeros(len(full), bool)
    for lo, hi in regions_nm:
        a, b = np.searchsorted(full, (1e7 / hi, 1e7 / lo))
        if a == 0 or b >= len(full):
            raise ValueError(f"{line_file.name} does not cover {lo:.0f}-{hi:.0f} nm")
        keep[a:b] = True
    keep &= np.arange(len(full)) % sampling == 0
    index = np.nonzero(keep)[0]
    if len(index) < 4:
        raise ValueError("fewer than 4 wavenumbers in the wavelength range of the data")
    return index, full[index]


def _read_rows(dataset, i: int, index: np.ndarray) -> np.ndarray:
    """``dataset[i, :, index]``, read as one block (fancy indexing in h5py is very slow)."""
    lo = int(index[0])
    return dataset[i, :, lo:int(index[-1]) + 1][:, index - lo]


def write_table(folder: Path, pressures, temperatures, tables, log: bool) -> None:
    """One BeAR species folder: ``filelist.dat`` and a float32 file per (pressure, temperature)."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["0.0 log" if log else "0.0 lin"]  # 0: already a cross-section, not an opacity per gram
    for i, p in enumerate(pressures):
        rows = tables(i)
        for j, t in enumerate(temperatures):
            name = f"p{i:02d}_t{j:02d}.bin"
            np.asarray(rows[j], np.float32).tofile(folder / name)
            lines.append(f"{p:.8e} {t:.4f} {name}")
    (folder / "filelist.dat").write_text("\n".join(lines) + "\n")


def cloud_folder(slope: float) -> str:
    """Folder of the made-up gas for ``slope``; the grey one keeps the name it had before there were others."""
    return "cloud" if slope == 0 else f"cloud{slope:g}"


def write_clouds(out: Path) -> None:
    """The tables of the made-up cloud gases that ``out`` doesn't have yet."""
    missing = [s for s in CLOUD_GASES if not (out / cloud_folder(s) / "filelist.dat").exists()]
    if missing:
        wavelength = 1e7 / np.loadtxt(out / "wavenumber_full.dat", skiprows=1)
    for slope in missing:
        row = np.log10(CLOUD_CROSS_SECTION) + slope * np.log10(wavelength / CLOUD_WAVELENGTH)
        write_table(out / cloud_folder(slope), [1.0], [1000.0], lambda i, row=row: [row], log=True)


def build(folder: str | Path, input_data: Path, species: list[str], regions_nm, sampling: int = 4) -> Path:
    """Write the BeAR tables for ``species`` below ``folder``; an identical earlier build is reused.

    Returns the folder with ``wavenumber_full.dat``, one folder per species, the CIA and the cloud.
    """
    import h5py

    files = {s: find_line_file(input_data, s) for s in species}
    cia = {}
    for symbol, pair in CIA_PAIRS.items():
        found = sorted((input_data / CIA / pair).glob("*/*.ciatable.petitRADTRANS.h5"))
        if not found:
            raise FileNotFoundError(f"No collision-induced absorption {pair} in {input_data / CIA}")
        cia[symbol] = found[0]
    recipe = {"regions": [[round(float(x), 6) for x in r] for r in regions_nm], "sampling": sampling, "version": 1,
              "files": {k: [str(f), f.stat().st_size, int(f.stat().st_mtime)] for k, f in {**files, **cia}.items()}}
    text = json.dumps(recipe, sort_keys=True)
    out = Path(folder) / hashlib.sha256(text.encode()).hexdigest()[:12]
    if (out / "recipe.json").exists():
        write_clouds(out)  # tables of an earlier version have the grey one only
        return out
    out.mkdir(parents=True, exist_ok=True)

    index, wavenumber = wavenumber_grid(next(iter(files.values())), regions_nm, sampling)
    for name, path in files.items():
        with h5py.File(path, "r") as f:
            grid = f["bin_edges"]
            if grid.shape[0] <= index[-1] or not np.allclose(grid[index[0]:index[-1] + 1][index - index[0]],
                                                             wavenumber, rtol=1e-8, atol=0):
                raise ValueError(f"{path.name} is on another wavenumber grid than {next(iter(files.values())).name}")
            if "temperature_grid_type" in f:
                kind = f["temperature_grid_type"][()][0]
                if (kind.decode() if isinstance(kind, bytes) else str(kind)) != "regular":
                    raise ValueError(f"{path.name}: only opacities on a regular temperature grid can be used")
            table = f["xsecarr"]
            write_table(out / name, f["p"][:], f["t"][:],
                        lambda i, table=table: np.log10(np.maximum(_read_rows(table, i, index).astype(float), 1e-36)),
                        log=True)
    for symbol, path in cia.items():
        with h5py.File(path, "r") as f:
            alpha = np.log10(np.maximum(f["alpha"][:] / LOSCHMIDT ** 2, 1e-90))
            # pow(10, float32) of the logarithm: values far below 1e-38 are fine
            rows = [np.interp(wavenumber, f["wavenumbers"][:], a, left=-90, right=-90) for a in alpha]
            write_table(out / symbol, [1.0], f["t"][:], lambda i, rows=rows: rows, log=True)
    with open(out / "wavenumber_full.dat", "w") as f:
        f.write(f"{len(wavenumber)}\n")
        np.savetxt(f, wavenumber, fmt="%.10f")
    write_clouds(out)
    (out / "recipe.json").write_text(text)  # last: marks a complete build
    return out
