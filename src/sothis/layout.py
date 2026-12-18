"""The project folder SOTHIS owns.

    <project>/
        <date>_<setting>/          one folder per observation
            raw/                   sorted copy of the ESO raw frames (recreated by reduce)
            extr/                  reduction products, reduce_cals.sh, reduction.log
            *.dat                  planet / anti-planet spectra from extract
        spectra/<obs>/             planet + anti spectra linked from <obs>/, and the
                                   *_preprocessed.csv files next to them
        spectra/*_allspectra.csv   merged table (plus spectra/weights/)
        stars/<obs>/               stellar spectrum and telluric mask
        models/                    petitRADTRANS models
        results/                   CCF files and all-rows CCF maps
        plots/
        logs/                      one log per sothis command

The per-observation part keeps the layout the CRIRES_LM workflow and the PSF
subtraction script already expect (extr/ next to raw/, spectra one level above
extr/), so their code does not need to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIRS = ("spectra", "stars", "models", "results", "plots", "logs")


@dataclass(frozen=True)
class ObservationDirs:
    """Paths inside one observation folder ``<project>/<date>_<setting>/``."""
    root: Path

    @property
    def name(self) -> str:
        """Folder name, ``<date>_<setting>``."""
        return self.root.name

    @property
    def raw(self) -> Path:
        """Sorted copy of the raw frames."""
        return self.root / "raw"

    @property
    def extr(self) -> Path:
        """Reduction products."""
        return self.root / "extr"

    @property
    def tmp(self) -> Path:
        """Scratch folder of the reduction."""
        return self.extr / "tmp"

    @property
    def reduction_script(self) -> Path:
        """Generated ``reduce_cals.sh``."""
        return self.extr / "reduce_cals.sh"

    @property
    def reduction_log(self) -> Path:
        """Log of the reduction script."""
        return self.extr / "reduction.log"

    ALL_ROWS = "postavg_spectra_all_rows_bgsub_nomodel.dat"

    def spectra(self, pattern: str = "postavg_planet_spectrum_*.dat") -> list[Path]:
        """Per-planet spectra (planet + anti), not the all-rows table."""
        return sorted(self.root.glob(pattern))

    @property
    def all_rows(self) -> Path:
        """One spectrum per slit row (extract mode 'all'), for detection maps."""
        return self.root / self.ALL_ROWS

    def frame_differences(self) -> list[Path]:
        """Per-pair A-B frames the PSF subtraction reads (the BmA twins are not counted)."""
        return sorted(self.extr.glob("cr2res_util_calib_science_AmB_indiv_*.fits"))


@dataclass(frozen=True)
class ProjectLayout:
    """Paths of the project folder; ``layout.spectra``, ``layout.models`` etc. give the shared sub-folders."""
    root: Path

    def observation(self, name: str) -> ObservationDirs:
        """Folders of observation ``name``."""
        return ObservationDirs(self.root / name)

    def observations(self) -> list[ObservationDirs]:
        """All observation folders that exist in the project."""
        if not self.root.is_dir():
            return []
        return [
            ObservationDirs(p)
            for p in sorted(self.root.iterdir())
            if p.is_dir() and p.name not in PROJECT_DIRS and not p.name.startswith(".")
        ]

    def __getattr__(self, item: str) -> Path:
        if item in PROJECT_DIRS:
            return self.root / item
        raise AttributeError(item)

    def create(self) -> None:
        """Create the shared sub-folders (spectra, stars, models, results, plots, logs)."""
        for d in PROJECT_DIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
