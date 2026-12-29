"""Stage 3: extracted spectra -> preprocessed, merged spectra -> CCF -> plots.

Every step works on both kinds of extraction (planet spectra and all rows):

    collect     link <obs>/postavg_*.dat into spectra/<obs>/
    tellurics   locate_telluric_lines.py on the star   (only with cut_tellurics)
    preprocess  sothis.analysis.preprocess, per file
    merge       sothis.analysis.merge, per file name; planet spectra
                in the planet's rest frame, all rows by default only corrected for
                the barycentric + systemic velocity (blind search)
    model       create_model_prt.py (petitRADTRANS), unless a model file is given
    subtract    sothis.analysis.subtract: remove a molecule from the planet spectra
                (only with analyse.subtract)
    ccf         planets:  weighted_ccf_refactored.py  -> results/<spectrum>_<species>_<vmr>.ccf
                all_rows: sothis.analysis.ccf_map      -> results/ccf_map_<planet>_<species>_<vmr>/
    plot        sothis.analysis.plot on every planet CCF -> plots/<ccf name>.png
                (all_rows: the detection map is drawn by ccf_map)

``analyse.planet`` picks one planet for the steps after merge; up to merge every
extracted planet is handled.

Every path is passed explicitly, so none of the scripts' ``data/CRIRES/...``
defaults are used. Files SOTHIS writes:

    spectra/<obs>/<name>.dat                       links to the extracted spectra
    spectra/<obs>/<name>_preprocessed.csv
    spectra/<name>_preprocessed_allspectra.parquet merged over observations
    spectra/<name>_preprocessed_allspectra.csv     planets only (the CCF reads csv)
    spectra/minus-<X>/<same name>.csv              planets with molecule X subtracted
    models/prt-flux_*.csv
"""

from __future__ import annotations

import contextlib
import logging
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

from .. import orbit, systemic
from ..config import Config, ConfigError, ModelSpec
from ..layout import ObservationDirs, ProjectLayout
from ..runner import StepFailed, require, run
from .reduce import get_reducer, reducer_for, resolve

log = logging.getLogger("sothis")

SCRIPTS = Path(__file__).resolve().parents[1] / "analysis" / "scripts"
STEPS = ("collect", "tellurics", "preprocess", "merge", "model", "subtract", "ccf", "plot")

PLANET_GLOB = "postavg_planet_spectrum_bgsub_nomodel_*.dat"
ALL_ROWS = ObservationDirs.ALL_ROWS
PREPROCESSED = "_preprocessed.csv"
MERGED = "_preprocessed_allspectra"


def star_dat_to_cr2res_fits(src: Path, dest: Path) -> None:
    """Write pycrires' star.dat (wavelength nm, flux, error) as a cr2res-style table.

    locate_telluric_lines.py reads columns ``NN_01_WL`` / ``NN_01_SPEC`` from
    extensions 1-3 (the three detectors) and merges and sorts them, so how the
    spectrum is split over the three extensions does not change its result.
    NaN rows (order edges) are dropped.
    """
    import numpy as np
    from astropy.io import fits

    data = np.loadtxt(src, usecols=(0, 1))
    data = data[np.all(np.isfinite(data), axis=1)]
    if len(data) < 3:
        raise StepFailed(f"{src}: fewer than 3 finite rows")
    data = data[np.argsort(data[:, 0])]
    hdus = [fits.PrimaryHDU()]
    for chip, part in enumerate(np.array_split(data, 3), start=1):
        cols = [fits.Column(name="01_01_WL", format="D", array=part[:, 0]),
                fits.Column(name="01_01_SPEC", format="D", array=part[:, 1])]
        hdus.append(fits.BinTableHDU.from_columns(cols, name=f"CHIP{chip}.INT1"))
    fits.HDUList(hdus).writeto(dest, overwrite=True)


def fancy(name: str, value) -> str:
    """One FancyArg argument: booleans are 0/1, lists comma-separated, always --name=value."""
    if isinstance(value, bool):
        value = int(value)
    elif isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    return f"--{name}={value}"


def anti_name(name: str) -> str:
    """File name of the anti (mirror) spectrum that belongs to planet spectrum ``name``."""
    return name.replace("_bgsub_", "_bgsub_anti_", 1)


def planet_index(name: str) -> int | None:
    """postavg_planet_spectrum_bgsub[_anti]_nomodel_<i>.dat -> i (None for all_rows)."""
    if not name.startswith("postavg_planet_spectrum_"):
        return None
    try:
        return int(Path(name).stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return None


def model_tag(model: Path) -> str:
    """'<species>_<vmr>' from a petitRADTRANS model name, for output names."""
    tokens = model.stem.split("_")
    species = next((t for t in tokens if t.startswith("species-")), "species-unknown")
    vmr = next((t for t in tokens if t.startswith("vmr-")), "vmr-unknown")
    if species == "species-unknown" or vmr == "vmr-unknown":
        raise StepFailed(
            f"{model.name}: model names must contain 'species-<X>' and 'vmr-<Y>' "
            "(as create_model_prt.py writes them); the CCF scripts read both from the name."
        )
    return f"{species.removeprefix('species-')}_{vmr.removeprefix('vmr-')}"


def model_planet(model: Path) -> str | None:
    """The planet tag of a model name (``..._planet-betPicb.csv`` -> ``betPicb``), or None."""
    m = re.search(r"_planet-([^_]+)$", Path(model).stem)
    return m.group(1) if m else None


def planet_matches(tag: str | None, planet: str) -> bool:
    """True if model planet ``tag`` ("bet Pic b", "betPicb" or just "b") names ``planet``; no tag matches all."""
    if not tag:
        return True
    t, p = tag.replace(" ", "").lower(), planet.replace(" ", "").lower()
    return t == p or (len(t) <= 2 and p.endswith(t))


class Analysis:
    """The analysis stage of one config. Each public method is one step and takes
    ``force`` (redo even if the output exists); :func:`run_stage` calls them in
    order.
    """
    def __init__(self, cfg: Config, band: str | None = None, nights: list[str] | None = None):
        """Set up paths and the environment passed to the analysis scripts.

        With ``band`` (several bands in one config) only ``nights`` are used and
        spectra/results/plots go to ``<band>`` subfolders, so different bands
        are never merged or cross-correlated together.
        """
        self.cfg = cfg
        self.a = cfg.analyse
        self.modes = cfg.analysis_modes()
        try:
            self.analysed = cfg.analysed_planets()  # file numbers of the planets to analyse
        except ConfigError as exc:
            raise StepFailed(str(exc)) from exc
        self.layout = ProjectLayout(cfg.project)
        self.band = band
        self.nights = nights
        sub = band or ""
        self.spectra = cfg.project / "spectra" / sub
        self.results = self.layout.results / sub
        self.plots = self.layout.plots / sub
        self.results.mkdir(parents=True, exist_ok=True)
        self.plots.mkdir(parents=True, exist_ok=True)
        self.stars = cfg.project / "stars"
        self.models_dir = cfg.project / "models"
        self.logfile = self.layout.logs / "analyse.log"
        self.failures: list[str] = []  # step parts that failed without stopping the rest
        self.env = {
            "SOTHIS_PLOTS": str(self.plots),
            "SOTHIS_RESULTS": str(self.results),
            "SOTHIS_LOGS": str(self.layout.logs),
            "MPLBACKEND": "Agg",
            systemic.ENV: repr(cfg.systemic_velocity),
            orbit.ENV: json.dumps(cfg.orbits),
        }
        for name in (systemic.ENV, orbit.ENV):
            os.environ[name] = self.env[name]  # for the steps that run in this process
        for note in self.a.notes:
            log.warning("config: %s", note)

    # -- helpers --------------------------------------------------------
    def _obs(self) -> list[ObservationDirs]:
        """Folders of the observations not marked ``skip``."""
        dirs = [resolve(obs, self.layout)[0] for obs in self.cfg.observations if not obs.skip]
        return [d for d in dirs if self.nights is None or d.name in self.nights]

    def _script(self, name: str, *args: str, what: str | None = None) -> None:
        """Run analysis script ``name`` with ``args`` (cwd = the scripts folder), logging to ``logs/analyse.log``."""
        run(
            [sys.executable, str(SCRIPTS / f"{name}.py"), *args],
            cwd=SCRIPTS,
            logfile=self.logfile,
            env=self.env,
            what=what or name,
        )

    def _wanted(self, dirs: ObservationDirs) -> list[str]:
        """Extracted .dat files of one observation that this analysis uses."""
        names = []
        if "planets" in self.modes:
            planets = sorted(p.name for p in dirs.root.glob(PLANET_GLOB))
            if not planets:
                raise StepFailed(f"{dirs.name}: no {PLANET_GLOB} (extraction 'planets'). "
                                 "Run 'sothis extract' first, or set analyse.spectra.")
            for p in planets:
                require(dirs.root / anti_name(p), "Every planet spectrum needs its _anti_ partner.")
                names += [p, anti_name(p)]
        if "all_rows" in self.modes:
            require(dirs.root / ALL_ROWS, f"Run 'sothis extract' with extraction all_rows for {dirs.name}.")
            names.append(ALL_ROWS)
        return names

    def _common_names(self) -> list[str]:
        """.dat names present in every observation folder of spectra/ (merge needs one per folder)."""
        obs = self._obs()
        if not obs:
            raise StepFailed("No observations to analyse (all skipped?).")
        sets = []
        for dirs in obs:
            folder = require(self.spectra / dirs.name, "Run 'sothis analyse --steps collect' first.")
            sets.append({p.name for p in folder.glob("postavg*.dat")})
        common = set.intersection(*sets)
        for dirs, names in zip(obs, sets):
            for extra in sorted(names - common):
                log.warning("%s/%s has no match in every observation; not merged", dirs.name, extra)
        wanted = [n for n in common if n == ALL_ROWS or planet_index(n) is not None]
        return sorted(n for n in wanted
                      if ("all_rows" in self.modes if n == ALL_ROWS else "planets" in self.modes))

    def _analysed_names(self) -> list[str]:
        """:meth:`_common_names` without the planets that are not analysed."""
        names = self._common_names()
        if "planets" in self.modes and self.a.planet and not any(planet_index(n) in self.analysed for n in names):
            raise StepFailed(f"No spectrum of {self.planets()[0]} that every night has "
                             f"({PLANET_GLOB.replace('*', str(self.analysed[0]))}): extract it, or mark the nights "
                             "without it with 'skip: true'")
        return [n for n in names if n == ALL_ROWS or planet_index(n) in self.analysed]

    def merged(self, dat_name: str, suffix: str = ".parquet") -> Path:
        """Path of the merged table for extracted file ``dat_name`` (``.parquet`` or ``.csv``)."""
        return self.spectra / f"{Path(dat_name).stem}{MERGED}{suffix}"

    def planet_for(self, dat_name: str) -> str:
        """NASA Exoplanet Archive name of the planet a spectrum belongs to (all rows: the first planet analysed)."""
        idx = planet_index(dat_name)
        try:
            return self.cfg.planet_name(self.analysed[0] if idx is None else idx)
        except ConfigError as exc:
            raise StepFailed(str(exc)) from exc

    def frame_for(self, dat_name: str) -> str:
        """planet frame for planet spectra; all rows: analyse.all_rows_frame (default system)."""
        return self.a.all_rows_frame if dat_name == ALL_ROWS else "planet"

    # -- steps ----------------------------------------------------------
    def collect(self, force: bool) -> None:
        """Link each observation's extracted spectra into ``spectra/<obs>/`` (and the star, if a step needs it)."""
        for dirs in self._obs():
            out = self.spectra / dirs.name
            out.mkdir(parents=True, exist_ok=True)
            for name in self._wanted(dirs):
                dest = out / name
                if dest.is_symlink() or dest.exists():
                    if not force:
                        continue
                    dest.unlink()
                os.symlink(dirs.root / name, dest)
            if self.a.cut_tellurics or self.a.subtract_star_lines:
                self._collect_star(dirs)
        log.info("== collect: %s -> %s", ", ".join(self.modes), self.spectra)

    def _collect_star(self, dirs: ObservationDirs) -> None:
        """Put the night's stellar spectrum in ``stars/<obs>/`` for the telluric step."""
        star = self.stars / dirs.name
        if star.exists():
            return
        star.mkdir(parents=True)
        obs = next(o for o in self.cfg.observations if resolve(o, self.layout)[0].name == dirs.name)
        if reducer_for(self.cfg, obs, layout=self.layout).makes_spectra:
            # pycrires nights: star.dat is the extracted (not telluric-corrected)
            # star. Repack it as the cr2res table locate_telluric_lines reads.
            src = require(dirs.root / "star.dat", f"Run 'sothis reduce' for {dirs.name} first.")
            star_dat_to_cr2res_fits(src, star / "star_from_star_dat.fits")
        else:
            src = require(dirs.extr / "cr2res_obs_nodding_extracted_combined.fits",
                          f"Run 'sothis reduce' for {dirs.name} first.")
            os.symlink(src, star / "cr2res_obs_nodding_extracted_combined.fits")

    def tellurics(self, force: bool) -> None:
        """Run ``locate_telluric_lines`` on every night's star (only with ``analyse.cut_tellurics``)."""
        if not self.a.cut_tellurics:
            log.info("== tellurics: skipped (analyse.cut_tellurics is false)")
            return
        for dirs in self._obs():
            self._collect_star(dirs)
            done = list((self.stars / dirs.name).glob("*.dat"))
            if done and not force:
                continue
            self._script(
                "locate_telluric_lines",
                fancy("folder", self.stars), fancy("obs_folder", dirs.name),
                fancy("ref_folder", self.spectra), fancy("show", False),
                what=f"tellurics {dirs.name}",
            )

    def preprocess(self, force: bool) -> None:
        """Preprocess every collected spectrum into ``<name>_preprocessed.csv`` (see :mod:`sothis.analysis.preprocess`)."""
        from ..analysis.preprocess import PreprocessOptions, output_path, preprocess_file

        opts = PreprocessOptions(**self.a.preprocess_options)
        for dirs in self._obs():
            table, checked = self._wavelengths(dirs)
            bad: list[tuple[float, float, str]] | None = None  # worked out once per night, only if something is preprocessed
            for name in self._wanted(dirs):
                src = require(self.spectra / dirs.name / name, "Run the collect step first.")
                if not force and not _outdated(output_path(src), src, *checked):
                    continue
                log.info("preprocess %s/%s", dirs.name, name)
                try:
                    if self.a.subtract_star_lines:
                        self._collect_star(dirs)
                    if bad is None:
                        bad = self._bad_orders(dirs)
                    preprocess_file(src, opts, self.stars, self.a.cut_tellurics, self.a.subtract_star_lines, table,
                                    self.a.errors == "scatter", bad)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise StepFailed(f"preprocess {dirs.name}/{name}: {exc}") from exc

    def _bad_orders(self, dirs: ObservationDirs) -> list[tuple[float, float, str]]:
        """Orders of one night to leave out (nights reduced with cr2res only), named in a warning."""
        from ..analysis.bad_orders import find_bad_orders

        star = dirs.extr / "cr2res_obs_nodding_extracted_combined.fits"
        if not self.a.leave_out_bad_orders or not star.exists():
            return []
        files = [self.spectra / dirs.name / name for name in self._wanted(dirs)]
        try:
            bad = find_bad_orders(star, files)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            log.warning("%s: cannot check for bad orders (%s); all orders are used", dirs.name, exc)
            return []
        if bad:
            log.warning("%s: %d of its orders can't be trusted and are left out:\n  %s", dirs.name, len(bad),
                        "\n  ".join(f"{first:.0f}-{last:.0f} nm: {why}" for first, last, why in bad))
        return bad

    def _wavelengths(self, dirs: ObservationDirs) -> tuple[list[dict] | None, list[Path]]:
        """Wavelength corrections of one night (L and M only) and the file that holds them."""
        from ..analysis.wavelength_check import CACHE, describe, night_corrections, pycrires_warning

        cache = self.spectra / dirs.name / CACHE
        if not self.a.check_wavelengths:
            if cache.exists():  # switched off after a run with it: preprocess again without the corrections
                cache.unlink()
                for f in (self.spectra / dirs.name).glob("*" + PREPROCESSED):
                    f.unlink()
            return None, []
        table = night_corrections(dirs.extr, cache)
        if table is None:
            message = pycrires_warning(dirs.root)
            if message:
                log.warning("%s: %s", dirs.name, message)
            return None, []
        lines = describe(table)
        if lines:
            log.warning("%s: the wavelengths do not match the telluric lines in %d of %d pieces; corrected:\n  %s",
                        dirs.name, len(lines), len(table), "\n  ".join(lines))
        missing = [f"{t['lo']:.0f}-{t['hi']:.0f}" for t in table if t["status"] == "unmeasured"]
        if lines and missing:
            log.warning("%s: too few telluric lines to check %s nm", dirs.name, ", ".join(missing))
        return table, [cache]

    def merge(self, force: bool) -> None:
        """Merge each spectrum over all nights into ``spectra/<name>_preprocessed_allspectra.parquet`` (+ csv for planets), velocity-corrected."""
        from ..analysis.merge import merge_folder
        from ..analysis.preprocess import output_path

        nights = [d.name for d in self._obs()]
        for name in self._common_names():
            csv_name = Path(name).stem + PREPROCESSED
            out = self.merged(name)
            # weighted_ccf_refactored.py reads csv only, so planet tables also get a .csv
            want_csv = name != ALL_ROWS
            use = nights
            if name == ALL_ROWS and self.a.all_rows_skip:
                use = [n for n in nights if not _skipped(n, self.a.all_rows_skip)]
                log.info("all rows: leaving out %s (analyse.all_rows_skip)",
                         ", ".join(sorted(set(nights) - set(use))) or "nothing")
                if not use:
                    raise StepFailed("analyse.all_rows_skip leaves no night for the all-rows map")
            inputs = [output_path(self.spectra / n / name) for n in use]
            frame = self.frame_for(name)
            # all rows in the planet frame hold the velocity of one planet: merge again for another one
            shifted = out.with_name(out.name + ".planet")
            other = (name == ALL_ROWS and frame == "planet"
                     and (shifted.read_text() if shifted.exists() else self.cfg.planet_name(0)) != self.planet_for(name))
            if not force and not other and not _outdated(out, *inputs) and (
                    not want_csv or not _outdated(self.merged(name, ".csv"), *inputs)):
                continue
            log.info("merge %s (%s frame)", name, frame)
            try:
                merge_folder(self.spectra, csv_name, self.planet_for(name), frame,
                             self.a.merge_options.get("chunk_gap", 1000), want_csv, use)
            except (OSError, ValueError, KeyError, StepFailed) as exc:
                if name != ALL_ROWS and planet_index(name) not in self.analysed:
                    log.warning("merge: %s left out, its planet is not analysed: %s", name, exc)
                    continue
                if isinstance(exc, StepFailed):
                    raise
                raise StepFailed(f"merge {name}: {exc}") from exc
            if name == ALL_ROWS:
                shifted.write_text(self.planet_for(name) if frame == "planet" else "")

    def _need_models(self) -> None:
        if not self.a.models:
            raise StepFailed(
                "No CCF template: set 'analyse: models:' to a model csv, or to "
                "'- species: [H2O]  vmr: [1e-4]' to build one with petitRADTRANS."
            )

    def planets(self) -> list[str]:
        """NASA Exoplanet Archive names of the planets to analyse, in file order."""
        return [self.cfg.planet_name(i) for i in self.analysed]

    def _models(self, planet: str, force: bool, build: bool) -> list[Path]:
        """Models in ``analyse.models`` for ``planet``; builds missing ones if ``build``.

        A model file is used for the planet its ``planet:`` key or its
        ``_planet-<x>`` name tag names (untagged files: every planet); a
        species/VMR entry is built for each planet with that planet's parameters.
        """
        self._need_models()
        out = []
        for spec in self.a.models:
            tag = spec.planet or (model_planet(spec.file) if spec.file is not None else None)
            if planet_matches(tag, planet):
                out.append(self._model(spec, planet, force, build))
        return out

    def _model(self, spec: ModelSpec, planet: str, force: bool, build: bool) -> Path:
        """Return the model file for ``spec`` and ``planet``: the given file, the newest matching one in ``models/``, or a new one from ``create_model_prt``."""
        if spec.file is not None:
            return require(spec.file, "Check 'analyse: models:'.")
        vmrs = "-".join(f"{float(v):.2e}" for v in spec.vmr)
        pattern = (f"prt-flux_wl-*_species-{'-'.join(spec.species)}_vmr-{vmrs}_*"
                   f"_planet-{planet.replace(' ', '')}.csv")
        merged_opts = {**self.a.model_options, **spec.options}
        wl = merged_opts.get("wl_range")
        if wl:
            pattern = pattern.replace("wl-*", f"wl-{float(wl[0]):.0f}nm-{float(wl[1]):.0f}nm", 1)
        # a model is reused only if it was built with the same options (sidecar <model>.options.json);
        # changing e.g. radius or rot in the config builds a new one
        wanted = json.dumps({k: str(v) for k, v in sorted({**merged_opts, "planet": planet}.items())})
        found = sorted((p for p in self.models_dir.glob(pattern)
                        if _sidecar(p).is_file() and _sidecar(p).read_text() == wanted),
                       key=lambda p: p.stat().st_mtime)
        if found and not force:
            return found[-1]
        if not build:
            raise StepFailed(f"No model matching {pattern} in {self.models_dir}; run the model step.")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        opts = dict(merged_opts)
        opts.setdefault("star_file", "none")  # explicit: no stellar spectrum, no contrast column
        start = time.time() - 1
        self._script(
            "create_model_prt", fancy("f", self.models_dir), fancy("planet", planet),
            fancy("species", spec.species), fancy("vmr", spec.vmr),
            *[fancy(k, v) for k, v in opts.items()], fancy("show", False),
            what=f"model {'-'.join(spec.species)}",
        )
        new = [p for p in self.models_dir.glob(pattern) if p.stat().st_mtime >= start]
        if not new:
            raise StepFailed(f"create_model_prt.py finished but wrote no {pattern}")
        built = max(new, key=lambda p: p.stat().st_mtime)
        _sidecar(built).write_text(wanted)
        return built

    def model(self, force: bool) -> None:
        """Build (or find) every model listed in ``analyse.models``."""
        for planet in self.planets():
            models = self._models(planet, force, build=True)
            if not models:
                log.warning("model: no model for %s in 'analyse: models:'", planet)
            for m in models:
                log.info("model %s: %s", planet, m)
                if model_planet(m) is None and len(self.planets()) > 1:
                    log.warning("model %s has no _planet-<x> tag: used for every planet "
                                "(add 'planet:' to its entry to restrict it)", m.name)

    # -- subtraction of a molecule --------------------------------------
    def _templates(self, planet: str, build: bool = False) -> list[Path]:
        """Model files of ``analyse.subtract`` for ``planet`` (empty: nothing to subtract for it)."""
        if self.a.subtract is None:
            return []
        out = []
        for want in self.a.subtract.models:
            if isinstance(want, Path):
                if planet_matches(model_planet(want), planet):
                    out.append(require(want, "Check 'analyse: subtract:'."))
                continue
            found = [m for m in self._models(planet, False, build=build)
                     if model_tag(m).rsplit("_", 1)[0] == want]
            if len(found) > 1:
                raise StepFailed(f"analyse.subtract: {len(found)} models of {want} for {planet} in "
                                 "'analyse: models:'; give the csv of the one to subtract instead of its name.")
            out += found
        tags = [model_tag(m) for m in out]
        if len(set(tags)) != len(tags):
            raise StepFailed("analyse.subtract: the same template is listed twice")
        return out

    def _minus(self, templates: list[Path]) -> str:
        """``minus-H2O``: folder and result label of spectra with ``templates`` subtracted."""
        return "minus-" + "+".join(model_tag(t).rsplit("_", 1)[0] for t in templates)

    def _weights_label(self) -> str:
        """``_likelihood-weights``: part of the result names, so that weightings don't overwrite each other (equal: empty)."""
        weights = self.a.ccf_options.get("night_weights", "equal")
        return "" if weights == "equal" else f"_{weights}-weights"

    def _planet_ccfs(self, name: str, planet: str, build: bool) -> list[tuple[str, Path, Path]]:
        """Every CCF to make for a planet spectrum: ``(kind, model, .ccf file)``.

        kind ``plain``: the merged spectrum; ``minus``: after the subtraction;
        ``check``: the subtracted template itself on the subtracted spectrum, with
        the night weights of its plain CCF, to show what is left of it.
        With a subtraction, only its templates and the H2O models (night weights)
        are also run on the plain spectrum.
        """
        stem = Path(name).stem + self._weights_label()
        models = self._models(planet, False, build=build)
        templates = self._templates(planet, build)
        if not templates:
            return [("plain", m, self.results / f"{stem}_{model_tag(m)}.ccf") for m in models]
        label = self._minus(templates)
        tags = {model_tag(t) for t in templates}
        everything = models + [t for t in templates if model_tag(t) not in {model_tag(m) for m in models}]
        plain = [m for m in everything if model_tag(m) in tags or "H2O" in model_tag(m).rsplit("_", 1)[0].split("-")]
        # H2O first: its run writes the reference weights the other molecules need
        plain.sort(key=lambda m: model_tag(m).rsplit("_", 1)[0] != "H2O")
        return ([("plain", m, self.results / f"{stem}_{model_tag(m)}.ccf") for m in plain]
                + [("check" if model_tag(m) in tags else "minus", m,
                    self.results / f"{stem}_{label}_{model_tag(m)}.ccf") for m in everything])

    def subtract(self, force: bool) -> None:
        """Subtract the ``analyse.subtract`` templates from every planet spectrum, one solved factor per night."""
        sub = self.a.subtract
        if sub is None:
            return
        names = [n for n in self._analysed_names() if n != ALL_ROWS and "_anti_" not in n]
        if not names:
            log.warning("subtract: only planet spectra are subtracted, and there are none (analyse.spectra)")
            return
        nights = [d.name for d in self._obs()]
        chosen = [n for n in nights if not sub.nights or _skipped(n, sub.nights)]
        if not chosen:
            raise StepFailed(f"analyse.subtract.nights {sub.nights} matches none of the nights")
        for name in names:
            planet = self.planet_for(name)
            templates = self._templates(planet, build=True)
            if not templates:
                log.warning("subtract: no template for %s; its spectra are not subtracted", planet)
                continue
            self._subtract_one(name, planet, templates, chosen, force)

    def _subtract_one(self, name: str, planet: str, templates: list[Path], chosen: list[str], force: bool) -> None:
        """Subtract ``templates`` from one planet spectrum; writes the csv, the factor table and the plot."""
        from ..analysis.subtract import plot_subtraction, subtract_templates

        import numpy as np
        import pandas as pd

        sub = self.a.subtract
        label = self._minus(templates)
        merged = require(self.merged(name, ".csv"), "Run the merge step first.")
        anti = require(self.merged(anti_name(name), ".csv"), "Run the merge step first.")
        folder = self.spectra / label
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / merged.name
        table_file = self.results / f"{Path(name).stem}_{label}.csv"
        co = self.a.ccf_options
        used = {k: co[k] for k in ("vel_linspace", "err_weight", "anti_SNR") if k in co}
        settings = json.dumps({"templates": [str(t) for t in templates], "nights": chosen, "min_snr": sub.min_snr,
                               "factors": sub.factors, **used}, sort_keys=True)
        same = _sidecar(dest).is_file() and _sidecar(dest).read_text() == settings
        if not force and same and table_file.exists() and not _outdated(dest, merged, anti, *templates):
            return
        grid = [int(x) for x in co.get("vel_linspace", (-300, 300, 601))]
        try:
            out, table, curves = subtract_templates(
                pd.read_csv(merged), pd.read_csv(anti) if co.get("anti_SNR", True) else None,
                {model_tag(t): pd.read_csv(t) for t in templates}, planet, nights=chosen,
                min_snr=sub.min_snr, factors=sub.factors, velocities=np.linspace(*grid),
                err_weight=bool(co.get("err_weight", True)))
        except (OSError, ValueError, KeyError) as exc:
            raise StepFailed(f"subtract {name}: {exc}") from exc
        _sidecar(dest).unlink(missing_ok=True)
        out.to_csv(dest, index=False)
        _link(anti, folder / anti.name)  # the anti spectrum is the noise reference: not subtracted
        table.to_csv(table_file, index=False, float_format="%.6g")
        plot_subtraction(table, curves, self.plots / f"{table_file.stem}.png")
        _sidecar(dest).write_text(settings)
        log.info("subtract %s -> %s\n%s", name, dest, table.to_string(index=False, float_format="%.2f"))
        for row in table[table["flag"] != ""].itertuples():
            log.warning("subtract %s: %s is not fully removed (S/N %.1f left at %+.0f km/s); the template's shape "
                        "does not match the data there", row.night, row.template, row.residual_snr,
                        row.residual_velocity)

    def _residual_input(self, merged: Path, model: Path, kind: str) -> tuple[Path, list[str]]:
        """CCF input of a subtracted spectrum, with its reference weights in place, and extra script arguments."""
        reference = "w_dict_ref_H2O.csv"
        folder, args = merged.parent, []
        exotic = not {"H2O", "CO"} & set(model_tag(model).rsplit("_", 1)[0].split("-"))
        weights = self.spectra / "weights" / reference
        if kind == "check" and not exotic:
            # the script takes the night weights from the reference file when told to
            # subtract; subtracting zero gives exactly that, with the template's own weights
            args = [fancy("subtract", [0, 0])]
            weights = self.spectra / "weights" / f"w_dict_{model_tag(model)}.csv"
            folder = folder / f"check-{model_tag(model)}"
            folder.mkdir(exist_ok=True)
            for f in (merged, merged.with_name(anti_name(merged.name))):
                _link(f, folder / f.name)
        elif not exotic:
            return merged, args
        (folder / "weights").mkdir(exist_ok=True)
        shutil.copy2(require(weights, "Run the CCF of the unsubtracted spectra first."), folder / "weights" / reference)
        return folder / merged.name, args

    def ccf(self, force: bool) -> None:
        """Cross-correlate each merged spectrum with each model: planets via ``weighted_ccf_refactored`` -> ``results/<spectrum>_<species>_<vmr>.ccf``; all rows via :meth:`_ccf_map`."""
        self._need_models()
        names = self._analysed_names()
        co = dict(self.a.ccf_options)
        map_only = {k: co.pop(k) for k in ("workers", "pixel_scale_arcsec", "center_row", "map_weights") if k in co}
        common = [fancy(k, v) for k, v in co.items()] + [fancy("show", self.a.show)]
        results = self.results
        jobs = []  # (spectrum, planet)
        for name in names:
            if "_anti_" in name:
                continue  # read by the CCF as the partner of the planet file
            if name == ALL_ROWS and self.frame_for(name) == "system":
                # blind search: the merged rows don't depend on the planet, so one map per planet model
                jobs += [(name, planet) for planet in self.planets()]
            else:
                jobs.append((name, self.planet_for(name)))
        for name, planet in jobs:
            try:
                models = self._models(planet, False, build=True)  # missing models are built here
                planned = [] if name == ALL_ROWS else self._planet_ccfs(name, planet, build=True)
            except StepFailed as exc:  # e.g. a model that can't be built: the other planets still run
                self.failures.append(str(exc))
                log.error("%s", exc)
                continue
            if not models:
                self.failures.append(f"ccf {name}: no model for {planet}")
                log.error("ccf %s: no model for %s; add one tagged _planet-<x> or with "
                          "'planet:' to 'analyse: models:'", name, planet)
            if name == ALL_ROWS:
                for model in models:
                    try:
                        self._ccf_map(name, model, model_tag(model), force, planet)
                    except StepFailed as exc:  # keep going: planet CCFs and plots still run
                        self.failures.append(str(exc))
                        log.error("%s", exc)
                continue
            for kind, model, dest in planned:
                try:
                    self._planet_ccf(name, planet, kind, model, dest, common, force)
                except StepFailed as exc:  # keep going with the other spectra/models and the plots
                    self.failures.append(str(exc))
                    log.error("%s", exc)

    def _planet_ccf(self, name: str, planet: str, kind: str, model: Path, dest: Path,
                    common: list[str], force: bool) -> None:
        """One planet CCF (``kind`` as in :meth:`_planet_ccfs`) into ``dest``, if it is out of date."""
        merged = self.merged(name, ".csv")
        if kind != "plain":
            merged = self.spectra / self._minus(self._templates(planet)) / merged.name
        anti = merged.with_name(anti_name(merged.name))
        if not force and not _outdated(dest, merged, anti, model):
            return
        self._exotic_reference(model)
        step = "merge" if kind == "plain" else "subtract"
        require(merged, f"Run the {step} step first.")
        require(anti, f"Run the {step} step first.")
        extra: list[str] = []
        if kind != "plain":
            merged, extra = self._residual_input(merged, model, kind)
        self._script(
            "weighted_ccf_refactored", fancy("f", merged), fancy("model", model),
            fancy("planet", planet), *common, *extra,
            what=f"ccf {dest.stem}",
        )
        shutil.copy2(merged.with_suffix(".ccf"), dest)
        if extra:  # the script also saves the (unchanged) spectra
            merged.with_name(merged.stem + "_subtracted.csv").unlink(missing_ok=True)
        log.info("ccf: %s", dest)

    def _ccf_map(self, name, model, tag, force, planet=None) -> None:
        """Run the all-rows CCF detection map for one model into ``results/ccf_map_<planet>_<species>_<vmr>/`` and copy its png to ``plots/``."""
        from ..analysis.ccf_map import run_ccf_map

        planet = planet or self.planet_for(name)
        ptag = planet.replace(" ", "")
        dest = self.results / f"ccf_map_{ptag}_{tag}"
        if not force and not _outdated(dest / "detection_map.npz", self.merged(name), model):
            return
        merged = require(self.merged(name), "Run the merge step first.")
        co = dict(self.a.ccf_options)
        if "workers" not in co and os.environ.get("SOTHIS_PROCESSES"):
            co["workers"] = int(os.environ["SOTHIS_PROCESSES"])
        kwargs = {
            "workers": int(co.get("workers", 0)),
            "rv_min": float(co.get("min_rv", 0.5)),
            "vel_linspace": tuple(int(v) for v in co.get("vel_linspace", (-300, 300, 601))),
            "err_weight": bool(co.get("err_weight", True)),
            "anti_snr": bool(co.get("anti_SNR", True)),
            "pixel_scale_arcsec": float(co.get("pixel_scale_arcsec", 0.056)),
            "center_row": int(co.get("center_row", 0)),
            "map_weights": str(co.get("map_weights", "equal")),
        }
        frame = self.frame_for(name)
        log.info("ccf map %s x %s (%s frame) -> %s", name, tag, frame, dest)
        try:
            with _tee(self.logfile):
                run_ccf_map(merged, model, dest, planet=planet, frame=frame, wip_name=self._wip_name(planet),
                            show=self.a.show, force=force, **kwargs)
        except (OSError, ValueError, RuntimeError) as exc:
            raise StepFailed(f"ccf map {tag}: {exc} (row logs in {dest / 'logs'})") from exc
        if (dest / "detection_map.png").exists():
            shutil.copy2(dest / "detection_map.png", self.plots / f"ccf_map_{ptag}_{tag}.png")

    def _current_ccfs(self) -> set[str] | None:
        """Names of the planet .ccf files the current models give (None if that can't be worked out)."""
        try:
            names = self._analysed_names()
            out = set()
            for name in names:
                if "_anti_" in name or name == ALL_ROWS:
                    continue
                out |= {dest.name for _, _, dest in self._planet_ccfs(name, self.planet_for(name), build=False)}
            return out
        except StepFailed:
            return None

    def _wip_name(self, planet: str) -> str | None:
        """whereistheplanet name (extract.planets) of ``planet``, for the expected position in the map."""
        names = self.cfg.extract.planets or []
        try:
            return names[self.analysed[self.planets().index(planet)]]
        except (ValueError, IndexError):
            return None

    def _exotic_reference(self, model: Path) -> None:
        """weighted_ccf_refactored needs weights/w_dict_ref_H2O.csv for species other than H2O/CO."""
        species = model_tag(model).split("_")[0].split("-")
        if "H2O" in species or "CO" in species:
            return
        weights = self.spectra / "weights"
        ref = weights / "w_dict_ref_H2O.csv"
        if ref.exists():
            return
        h2o = sorted(weights.glob("w_dict_H2O_*.csv"))
        if len(h2o) == 1:
            shutil.copy2(h2o[0], ref)
            log.info("ccf: using %s as the H2O reference weights", h2o[0].name)
            return
        raise StepFailed(
            f"{'-'.join(species)} needs H2O reference weights ({ref}). List an H2O model "
            "first in 'analyse: models:' (its run writes weights/w_dict_H2O_<vmr>.csv), "
            "or copy the one to use to w_dict_ref_H2O.csv."
        )

    def plot(self, force: bool) -> None:
        """Plot every ``results/*.ccf`` (CCF and anti-CCF in S/N) to ``plots/<name>.png``."""
        from ..analysis.plot import plot_ccf

        current = self._current_ccfs()
        for ccf in sorted(self.results.glob("*.ccf")):
            if current is not None and ccf.name not in current:
                log.info("plot: skipping %s (not from the current 'analyse: models:' and planet)", ccf.name)
                continue
            png = self.plots / f"{ccf.stem}.png"
            if not force and not _outdated(png, ccf):
                continue
            parts = ccf.stem.rsplit("_", 2)  # <spectrum>_<species>_<vmr>
            title = parts[-2] if len(parts) == 3 else ccf.stem
            minus = re.search(r"_minus-([^_]+)$", parts[0])
            weights = re.search(r"_([a-z]+)-weights(_minus-[^_]+)?$", parts[0])
            title += f" ({minus.group(1)} subtracted)" if minus else ""
            title += f", {weights.group(1)} weights" if weights else ""
            plot_ccf(ccf, png, title=title, show=self.a.show)


class _Tee:
    """File-like object that writes to several streams at once."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def _tee(logfile: Path):
    """Copy print() output of in-process steps to the console and the stage log."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a", encoding="utf-8") as fh, contextlib.redirect_stdout(_Tee(sys.stdout, fh)):
        yield


def _link(src: Path, dest: Path) -> None:
    """(Re)make the symbolic link ``dest`` -> ``src``."""
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    os.symlink(src.resolve(), dest)


def _sidecar(model: Path) -> Path:
    """File next to a built model that records the options it was built with."""
    return model.with_name(model.name + ".options.json")


def _skipped(night: str, skip: list[str]) -> bool:
    """True if ``night`` (<date>_<setting>) is named in ``skip`` by its name or its band letter (e.g. K)."""
    setting = night.rsplit("_", 1)[-1]
    return any(night == s or (len(s) == 1 and setting.upper().startswith(s.upper())) for s in skip)


def _outdated(output: Path, *inputs: Path) -> bool:
    """True if ``output`` is missing or older than any existing ``inputs`` (so new nights or a new model are picked up)."""
    if not output.exists():
        return True
    newest = max((i.stat().st_mtime for i in inputs if i.exists()), default=0)
    return newest > output.stat().st_mtime


def run_stage(cfg: Config, steps: list[str] | None = None, force: bool = False) -> None:
    """Run the analysis steps (all, or ``steps``) in pipeline order. ``force`` redoes finished steps."""
    steps = list(steps or STEPS)
    bad = set(steps) - set(STEPS)
    if bad:
        raise StepFailed(f"Unknown analyse steps {sorted(bad)}; choose from {STEPS}")
    # All nights are merged and cross-correlated together, bands included
    # (preprocess is per night; merge and CCF combine every night).
    an = Analysis(cfg)
    an.layout.create()
    log.info("== analyse: spectra %s, %s", " + ".join(an.modes), ", ".join(an.planets()))
    for step in STEPS:  # always in pipeline order
        if step in steps:
            log.info("== analyse: %s", step)
            getattr(an, step)(force)
    if an.failures:
        raise StepFailed("analyse finished with errors (other results and plots were made):\n  "
                         + "\n  ".join(an.failures))
