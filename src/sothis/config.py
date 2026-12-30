"""Per-target configuration.

One YAML file describes one target (star + planets) and every observation of
it. All paths a run needs come from here, so nothing in the package refers to a
particular machine. See ``examples/betapic.yaml`` for a commented example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .orbit import check as check_orbits
from .orbit import plain_name
from .systemic import systemic_velocity


class ConfigError(ValueError):
    """Raised when the config file is missing a value or has a wrong one."""


def _path(value: str | None, base: Path) -> Path | None:
    """Resolve a config path: ``~`` expanded, relative paths taken from ``base`` (the config's folder). Empty -> None."""
    if value in (None, ""):
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def wip_system(target: str) -> str:
    """Star name as whereistheplanet writes it: lower case, no spaces or dots.

    beta Pic is betapic there, also when the target has its NASA archive name (bet Pic).
    """
    name = "".join(target.lower().replace(".", "").replace("*", "").split())
    return "betapic" if name in ("betpic", "betapic", "betpictoris", "betapictoris") else name


def band_of(setting: str | None) -> str:
    """Band group of a CRIRES+ setting: 'LM' for L/M settings (reduced and analysed together), else its letter (K, H, J, Y)."""
    letter = (setting or "?").strip()[:1].upper()
    return "LM" if letter in ("L", "M") else letter


@dataclass
class Observation:
    """One night with one wavelength setting.

    ``raw`` is the folder you downloaded from the ESO archive (FITS + XML). It is
    only ever read. ``name`` becomes the observation folder inside the project,
    ``<date>_<setting>`` by default, which is what the PSF-subtraction step uses
    to look up the planet position.
    """

    raw: Path | None = None
    name: str | None = None
    setting: str | None = None
    exposure_time: float | None = None
    skip: bool = False
    reducer: str | None = None  # override reduce.reducer for this night


@dataclass
class ReduceConfig:
    """The ``reduce:`` section: which reducer to use and its molecfit settings."""
    reducer: str = "auto"  # auto (HiRISE frames -> hirise; else from the setting: L/M -> crires_lm, K/H/J/Y -> pycrires) | crires_lm | pycrires | hirise
    molecfit_backend: str = "auto"  # auto: patched native lib on macOS ARM, else podman container
    mf_wlc_max: float = 0.03  # MF_WLC_MAX, bound on molecfit wavelength coefficients
    gdas_profile: str = "auto"  # molecfit GDAS_PROFILE: auto (download, else monthly average) | none (monthly average)
    molecfit_plugins: str | None = None  # esorex molecfit plugin dir; found under Homebrew if unset
    clean: bool = False  # True: delete SOTHIS-made raw/ and extr/ before reducing


@dataclass
class ExtractConfig:
    """The ``extract:`` section: PSF-subtraction mode (planets, all_rows or both), planet names and spline options."""
    script: str = "PSF_subtraction_all_rows"
    # planets: optimal extraction at each planet's predicted separation (+ the
    # mirrored anti position); all_rows: one spectrum per slit row (detection
    # maps); both. Same option as the pycrires reducer's 'extraction'.
    extraction: str | None = None
    planets: list[str] | None = None  # whereistheplanet names, e.g. [betapicb, betapicc]
    modes: list[str] | None = None  # old form: [all] or planet names; still accepted
    normalised_total_flux: bool = True
    uniform_knots: bool = True
    check_plots: bool = False
    apply_flat: bool = False  # divide the single A-B images by the normalised flat of the night (L and M)


# Options SOTHIS passes through to each analysis script, by script argument name.
PREPROCESS_OPTIONS = ("std_treshold", "peak_width", "crop_nm", "chunk_gap", "min_points")
MERGE_OPTIONS = ("chunk_gap",)
MODEL_OPTIONS = ("wl_range", "T_int", "radius", "log_g", "k_IR", "rot", "epsilon", "star_file")
CCF_OPTIONS = ("min_rv", "vel_linspace", "err_weight", "anti_SNR", "night_weights", "noise",
               "workers", "pixel_scale_arcsec", "center_row", "map_weights")  # last four: all_rows only
ERRORS = ("extracted", "scatter")
NIGHT_WEIGHTS = ("equal", "snr")
NOISE = ("auto", "largest", "anti")
MAP_WEIGHTS = ("equal", "sensitivity", "likelihood", "snr")
SPECTRA_MODES = ("auto", "planets", "all_rows", "both")
_OLD_ANALYSE_KEYS = ("spectrum", "species", "model_folder", "star_spectrum", "reference_model")


@dataclass
class ModelSpec:
    """One cross-correlation template: a ready csv, or species + VMRs to build one."""

    file: Path | None = None
    species: list[str] | None = None
    vmr: list[str] | None = None
    # planet the template is for ("bet Pic c" or just "c"); None: a file's
    # "_planet-<x>" name tag decides, a built model is made for every planet
    planet: str | None = None
    # create_model_prt options for this entry only, over analyse.model_options
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubtractConfig:
    """``analyse.subtract``: remove a molecule from the planet spectra before the CCF."""
    # species of an 'analyse.models' entry (H2O, or H2O-CO for a mixed one), or a model csv
    models: list[str | Path] = field(default_factory=list)
    nights: list[str] = field(default_factory=list)  # night names or band letters; empty = all
    min_snr: float = 5.0  # nights where the template is detected below this are left as they are
    factors: dict[str, float] = field(default_factory=dict)  # fixed factor per night; the others are solved


@dataclass
class AnalyseConfig:
    """The ``analyse:`` section: which spectra to analyse, models, and options passed to each analysis step."""
    # auto: follow the extraction setting (extract.extraction, or the pycrires one)
    spectra: str = "auto"
    # NASA Exoplanet Archive names, in the order of the extracted planets
    # (postavg_..._nomodel_0.dat is the first). Default: "<target> <planet>".
    planet_names: list[str] | None = None
    # the one planet to analyse ("c" or "bet Pic c"); None: every planet with a name. The steps
    # up to merge still handle every extracted planet
    planet: str | None = None
    cut_tellurics: bool = False  # needs locate_telluric_lines on the star first
    subtract_star_lines: bool = False  # fit and subtract the star's leftover lines in preprocess
    check_wavelengths: bool = True  # L and M: check the wavelengths with the telluric lines, correct wrong pieces
    leave_out_bad_orders: bool = True  # L and M: orders without light, or with errors far too small, are left out in preprocess
    errors: str = "extracted"  # extracted, or scatter: one factor per spectrum so that errors match the scatter of the flux
    # velocity frame for all-rows spectra: system (barycentric + systemic only,
    # blind search: CCF peak at 0 = star, elsewhere = planet) or planet
    all_rows_frame: str = "system"
    # nights (name) or bands (letter, e.g. K) left out of the all-rows map only
    all_rows_skip: list[str] = field(default_factory=list)
    models: list[ModelSpec] = field(default_factory=list)
    subtract: SubtractConfig | None = None
    model_options: dict[str, Any] = field(default_factory=dict)
    preprocess_options: dict[str, Any] = field(default_factory=dict)
    merge_options: dict[str, Any] = field(default_factory=dict)
    ccf_options: dict[str, Any] = field(default_factory=dict)
    show: bool = False
    notes: list[str] = field(default_factory=list)  # messages about old keys


@dataclass
class RetrieveConfig:
    """The ``retrieve:`` section: free retrieval of one planet with BeAR (``sothis retrieve``, optional install)."""
    name: str = "retrieval"  # folder below <project>/retrieval; another name keeps an earlier run
    planet: int | str | None = None  # letter, name or file number (0: first); default: analyse.planet, else the first
    species: list[str] = field(default_factory=lambda: ["H2O", "CO"])  # H2O, CO, 13CO, ...; H2O__POKAZATEL picks a line list
    profile: str = "nodes"  # nodes: free temperatures; gradients: smooth, free slopes; eddington: T_int and k_IR, as the CCF templates
    clouds: bool | str = False  # true or grey: one grey cloud; power: its opacity changes with wavelength
    priors: dict[str, Any] = field(default_factory=dict)  # parameter: [lowest, highest], or a number to fix it
    skip: list[str] = field(default_factory=list)  # nights (name) or bands (letter, e.g. H) left out
    skip_wavelengths: list[list[float]] = field(default_factory=list)  # [from, to] in nm, left out in all nights
    flux_scale: str = "night"  # one free flux scale per night, or all: the same for all nights
    flux_error: float = 0.1  # relative error of the flux calibration per night; only used if priors has a radius
    noise_factor: float | dict[str, float] = 1.0  # one number, or {all: 4, H: 10} per band or night; how much larger the real scatter is than random noise; ln L of the spectra is divided by its square
    photometry: list[dict] = field(default_factory=list)  # {wavelengths: [nm, nm], contrast, error}; needs a radius in priors
    free_flux: list[str] = field(default_factory=list)  # nights or band letters whose flux scale stays free of the radius
    limb_darkening: float = 0.81
    resolution: float = 100_000  # resolving power of the spectrograph
    star_file: Path | None = None  # default: analyse.model_options.star_file
    opacities: Path | None = None  # petitRADTRANS's input_data folder; default: the one petitRADTRANS uses
    sampling: int = 4  # every n-th wavelength of the opacity files (R = 1e6)
    levels: int = 60  # pressure levels, 100 to 1e-6 bar
    live_points: int = 1000
    effective_samples: int = 5000
    cores: int = 0  # models computed at the same time on a CPU; 0: half of the machine's cores
    gpu: bool = False  # BeAR on an NVIDIA GPU (driver 580 or newer)
    seed: int | None = None


def _check_band(band: Any) -> dict[str, Any]:
    """One entry of ``retrieve.photometry`` with plain numbers."""
    try:
        low, high = (float(x) for x in band["wavelengths"])
        checked = {"wavelengths": [low, high], "contrast": float(band["contrast"]), "error": float(band["error"])}
        good = 0 < low < high and checked["error"] > 0 and set(band) == set(checked)
    except (KeyError, TypeError, ValueError):
        good = False
    if not good:
        raise ConfigError("retrieve.photometry: every entry needs wavelengths: [nm, nm], contrast (planet / star) and "
                          f"error, not {band}")
    return checked


def _check_retrieve(r: RetrieveConfig) -> RetrieveConfig:
    """Raise :class:`ConfigError` for values that can't work."""
    for key in ("species", "skip", "free_flux"):
        value = getattr(r, key)
        setattr(r, key, [str(x) for x in ([value] if isinstance(value, str) else value or [])])
    if not r.species or len(set(r.species)) != len(r.species):
        raise ConfigError("retrieve.species must be a list of different molecules")
    if r.profile not in ("nodes", "gradients", "eddington"):
        raise ConfigError("retrieve.profile must be nodes, gradients or eddington")
    r.clouds = True if r.clouds == "grey" else r.clouds
    if not isinstance(r.clouds, bool) and r.clouds != "power":
        raise ConfigError("retrieve.clouds must be false, true (grey) or power")
    if r.flux_scale not in ("night", "all"):
        raise ConfigError("retrieve.flux_scale must be night or all")
    try:
        r.skip_wavelengths = [[float(low), float(high)] for low, high in r.skip_wavelengths or []]
    except (TypeError, ValueError):
        raise ConfigError("retrieve.skip_wavelengths is a list of [from, to] in nm, e.g. [[3470, 3530]]") from None
    if any(low >= high for low, high in r.skip_wavelengths):
        raise ConfigError("retrieve.skip_wavelengths: every stretch must be [from, to] with from < to")
    r.photometry = [_check_band(b) for b in r.photometry or []]
    if r.free_flux and r.flux_scale == "all":
        raise ConfigError("retrieve.free_flux needs flux_scale: night")
    if isinstance(r.planet, (list, tuple, dict, bool, float)):
        raise ConfigError("retrieve.planet is one planet, e.g. b or bet Pic b")
    r.priors = r.priors or {}
    if not isinstance(r.priors, dict):
        raise ConfigError("retrieve.priors is a mapping: {log_g: [3.5, 5]}")
    try:  # YAML reads 1e5 as text
        r.limb_darkening, r.resolution, r.flux_error = float(r.limb_darkening), float(r.resolution), float(r.flux_error)
        many = isinstance(r.noise_factor, dict)
        r.noise_factor = {str(k): float(v) for k, v in r.noise_factor.items()} if many else float(r.noise_factor)
        for key in ("sampling", "levels", "live_points", "effective_samples", "cores"):
            setattr(r, key, int(getattr(r, key)))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"retrieve: {exc}") from exc
    if min(r.sampling, r.live_points, r.effective_samples) < 1 or r.levels < 10 or r.cores < 0:
        raise ConfigError("retrieve: sampling, levels, live_points, effective_samples or cores is too small")
    if not all(f >= 1 for f in (r.noise_factor.values() if many else [r.noise_factor])):
        raise ConfigError("retrieve.noise_factor must be 1 or larger")
    if many and "all" not in r.noise_factor:
        raise ConfigError("retrieve.noise_factor: give 'all' too, for the other nights: {all: 4, H: 10}")
    if not r.flux_error > 0:
        raise ConfigError("retrieve.flux_error must be above 0 (0.1 = 10%)")
    if not str(r.name) or "/" in str(r.name) or str(r.name).startswith("."):
        raise ConfigError("retrieve.name must be a plain folder name")
    return r


def _subtract_section(value: Any, base: Path) -> SubtractConfig | None:
    """Parse ``analyse.subtract``: a name, a list of names, or a mapping with ``models:`` and options."""
    if not value:
        return None
    if isinstance(value, (str, list)):
        value = {"models": value}
    if not isinstance(value, dict) or set(value) - set(SubtractConfig.__dataclass_fields__):
        raise ConfigError("analyse.subtract: give a list such as [H2O], or a mapping with "
                          f"{list(SubtractConfig.__dataclass_fields__)}")

    def names(key: str) -> list[str]:
        """``value[key]`` as a list of strings."""
        v = value.get(key) or []
        return [str(x) for x in ([v] if isinstance(v, str) else v)]

    models = [_path(m, base) if m.endswith(".csv") else m for m in names("models")]
    if not models:
        raise ConfigError("analyse.subtract: 'models:' is empty")
    try:
        factors = {str(k): float(v) for k, v in (value.get("factors") or {}).items()}
        min_snr = float(value.get("min_snr", SubtractConfig.min_snr))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ConfigError("analyse.subtract: 'factors' is {night: number} and 'min_snr' a number") from exc
    if factors and len(models) > 1:
        raise ConfigError("analyse.subtract: 'factors' can only be given with a single model")
    return SubtractConfig(models=models, nights=names("nights"), min_snr=min_snr, factors=factors)


def _analyse_section(data: dict[str, Any], base: Path) -> AnalyseConfig:
    """Parse and check the ``analyse:`` section; old keys are mapped to new ones and reported in ``notes``."""
    data = dict(data or {})
    notes = []
    old = {k: data.pop(k) for k in _OLD_ANALYSE_KEYS if k in data}
    allowed = set(AnalyseConfig.__dataclass_fields__) - {"notes"}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"'analyse': unknown keys {sorted(unknown)}")

    spectra = str(data.get("spectra", "auto"))
    if spectra not in SPECTRA_MODES:
        raise ConfigError(f"analyse.spectra must be one of {SPECTRA_MODES}")

    def options(key: str, names: tuple[str, ...]) -> dict[str, Any]:
        """Return the ``analyse.<key>`` option dict, rejecting names not in ``names``."""
        opts = dict(data.get(key) or {})
        bad = set(opts) - set(names)
        if bad:
            raise ConfigError(f"analyse.{key}: unknown keys {sorted(bad)}; allowed: {list(names)}")
        return opts

    model_options = options("model_options", MODEL_OPTIONS)
    if "star_file" in model_options:
        model_options["star_file"] = _path(model_options["star_file"], base)

    models = []
    for i, item in enumerate(data.get("models") or []):
        if isinstance(item, str):
            item = {"file": item}
        if not isinstance(item, dict) or set(item) - {"file", "species", "vmr", "planet", "options"}:
            raise ConfigError(f"analyse.models[{i}]: give 'file:', or 'species:' and 'vmr:' (optional 'planet:', 'options:')")
        entry_options = dict(item.get("options") or {})
        bad = set(entry_options) - set(MODEL_OPTIONS)
        if bad:
            raise ConfigError(f"analyse.models[{i}].options: unknown keys {sorted(bad)}; allowed: {list(MODEL_OPTIONS)}")
        if "star_file" in entry_options:
            entry_options["star_file"] = _path(entry_options["star_file"], base)
        planet = str(item["planet"]) if item.get("planet") else None
        if item.get("file"):
            models.append(ModelSpec(file=_path(item["file"], base), planet=planet))
            continue
        species = item.get("species")
        vmr = item.get("vmr")
        species = [species] if isinstance(species, str) else species
        vmr = [vmr] if isinstance(vmr, (str, int, float)) else vmr
        if not species or not vmr or len(species) != len(vmr):
            raise ConfigError(f"analyse.models[{i}]: 'species' and 'vmr' must be lists of equal length")
        models.append(ModelSpec(species=[str(s) for s in species], vmr=[str(v) for v in vmr], planet=planet,
                                options=entry_options))

    if "reference_model" in old:
        if not models:
            models.append(ModelSpec(file=_path(old["reference_model"], base)))
        notes.append("analyse.reference_model is now 'models: [<file>]'")
    if "star_spectrum" in old:
        model_options.setdefault("star_file", _path(old["star_spectrum"], base))
        notes.append("analyse.star_spectrum is now 'model_options: star_file:'")
    for k in ("spectrum", "species", "model_folder"):
        if k in old:
            notes.append(f"analyse.{k} is no longer used (ignored)")

    frame = str(data.get("all_rows_frame", "system"))
    if frame not in ("system", "planet"):
        raise ConfigError("analyse.all_rows_frame must be system or planet")

    ccf_options = options("ccf_options", CCF_OPTIONS)
    if ccf_options.get("map_weights", "equal") not in MAP_WEIGHTS:
        raise ConfigError(f"analyse.ccf_options.map_weights must be one of {MAP_WEIGHTS}")
    errors = str(data.get("errors", "extracted"))
    if errors not in ERRORS:
        raise ConfigError(f"analyse.errors must be one of {ERRORS}")
    if ccf_options.get("night_weights", "equal") not in NIGHT_WEIGHTS:
        raise ConfigError(f"analyse.ccf_options.night_weights must be one of {NIGHT_WEIGHTS}")
    if ccf_options.get("noise", "auto") not in NOISE:
        raise ConfigError(f"analyse.ccf_options.noise must be one of {NOISE}")

    if isinstance(data.get("planet"), (list, tuple, dict)):
        raise ConfigError("analyse.planet is one planet, e.g. b or bet Pic b")
    names = data.get("planet_names")
    if isinstance(names, str):
        names = [names]
    return AnalyseConfig(
        spectra=spectra,
        planet_names=[str(n) for n in names] if names else None,
        planet=str(data["planet"]) if data.get("planet") else None,
        cut_tellurics=bool(data.get("cut_tellurics", False)),
        subtract_star_lines=bool(data.get("subtract_star_lines", False)),
        check_wavelengths=bool(data.get("check_wavelengths", True)),
        leave_out_bad_orders=bool(data.get("leave_out_bad_orders", True)),
        errors=errors,
        all_rows_frame=frame,
        all_rows_skip=[str(x) for x in (data.get("all_rows_skip") or [])],
        models=models,
        subtract=_subtract_section(data.get("subtract"), base),
        model_options=model_options,
        preprocess_options=options("preprocess_options", PREPROCESS_OPTIONS),
        merge_options=options("merge_options", MERGE_OPTIONS),
        ccf_options=ccf_options,
        show=bool(data.get("show", False)),
        notes=notes,
    )


@dataclass
class Config:
    """A whole target config (one YAML file).

    Load with ``Config.load("betapic.yaml")``. Holds the target, its planets, the
    project folder SOTHIS writes into, the observations and the ``reduce``,
    ``extract``, ``analyse`` and ``retrieve`` sections; reducer-specific sections (e.g.
    ``pycrires:``) stay in ``extra``.
    """
    path: Path
    target: str
    planets: list[str]
    project: Path
    observations: list[Observation]
    systemic_velocity: float  # of the star, km/s
    orbits: dict[str, dict] = field(default_factory=dict)  # {planet: orbit}, wins over data/orbits.yaml
    reduce: ReduceConfig = field(default_factory=ReduceConfig)
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    analyse: AnalyseConfig = field(default_factory=AnalyseConfig)
    retrieve: RetrieveConfig = field(default_factory=RetrieveConfig)
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Read and check a YAML config file. Raises :class:`ConfigError` on any problem."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        with path.open() as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ConfigError(f"{path}: top level must be a mapping")
        return cls.from_dict(raw, base=path.parent, path=path)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], base: Path, path: Path | None = None) -> "Config":
        """Build a config from an already-parsed dict; relative paths are taken from ``base``."""
        raw = dict(raw)
        target = raw.pop("target", None) or {}
        if isinstance(target, str):
            target = {"name": target}
        if not target.get("name"):
            raise ConfigError("'target: name:' is required")
        unknown = sorted(str(k) for k in set(target) - {"name", "planets", "systemic_velocity", "orbits"})
        if unknown:
            raise ConfigError(f"'target': unknown keys {unknown}")
        try:
            velocity = systemic_velocity(str(target["name"]), target.get("systemic_velocity"))
            orbits = check_orbits(target.get("orbits"))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

        project = _path(raw.pop("project", None), base)
        if project is None:
            raise ConfigError("'project:' (the folder SOTHIS writes into) is required")

        observations = []
        for i, item in enumerate(raw.pop("observations", None) or []):
            if isinstance(item, str):
                item = {"raw": item}
            unknown = set(item) - set(Observation.__dataclass_fields__)
            if unknown:
                raise ConfigError(f"observations[{i}]: unknown keys {sorted(unknown)}")
            item = dict(item)
            raw_value = item.get("raw")
            if raw_value and any(c in str(raw_value) for c in "*?["):
                # a pattern such as ~/ESO/* : one observation per matching folder
                if item.get("name"):
                    raise ConfigError(f"observations[{i}]: 'name' cannot be used with a pattern in 'raw'")
                pattern = _path(raw_value, base)
                matches = sorted(m for m in Path(pattern.anchor).glob(str(pattern.relative_to(pattern.anchor)))
                                 if m.is_dir())
                if not matches:
                    raise ConfigError(f"observations[{i}]: no folder matches {raw_value!r}")
                observations.extend(Observation(**{**item, "raw": m}) for m in matches)
                continue
            item["raw"] = _path(raw_value, base)
            if item["raw"] is None and not item.get("name"):
                raise ConfigError(f"observations[{i}]: give 'raw' or 'name'")
            observations.append(Observation(**item))

        def section(name: str, kls, path_keys=()):
            """Build dataclass ``kls`` from section ``name``, rejecting unknown keys and resolving ``path_keys``."""
            data = dict(raw.pop(name, None) or {})
            unknown = set(data) - set(kls.__dataclass_fields__)
            if unknown:
                raise ConfigError(f"'{name}': unknown keys {sorted(unknown)}")
            for k in path_keys:
                if k in data:
                    data[k] = _path(data[k], base)
            return kls(**data)

        known = ("target", "project", "observations", "reduce", "pycrires", "hirise", "extract", "analyse", "retrieve")
        unknown = [str(k) for k in raw if k not in known]
        if unknown:
            raise ConfigError(f"unknown sections {sorted(unknown)}; allowed: {list(known)}")
        cfg = cls(
            path=path or base / "config.yaml",
            target=str(target["name"]),
            planets=[str(p) for p in target.get("planets", ["b"])],
            project=project,
            observations=observations,
            systemic_velocity=velocity,
            orbits=orbits,
            reduce=section("reduce", ReduceConfig),
            extract=section("extract", ExtractConfig),
            analyse=_analyse_section(raw.pop("analyse", None), base),
            retrieve=_check_retrieve(section("retrieve", RetrieveConfig, ("star_file", "opacities"))),
            extra=raw,
        )
        cfg._normalise_extract()
        cfg.analysed_planets()  # raises if analyse.planet is not one of the extracted planets
        cfg.retrieved_planet()
        return cfg

    def _normalise_extract(self) -> None:
        """Fill in ``extract.extraction`` and ``extract.planets`` from the old ``modes`` key or the target name."""
        ex = self.extract
        modes = ex.modes or []
        if ex.extraction is None:
            named = [m for m in modes if m != "all"]
            ex.extraction = "planets" if named else "all_rows"  # default: all rows
        if ex.extraction not in ("planets", "all_rows", "both"):
            raise ConfigError("extract.extraction must be planets, all_rows or both")
        if not isinstance(ex.apply_flat, bool):
            raise ConfigError(f"extract.apply_flat must be true or false, not {ex.apply_flat!r}")
        if ex.planets is None:
            named = [m for m in modes if m != "all"]
            ex.planets = named or [wip_system(self.target) + p for p in self.planets]

    # ------------------------------------------------------------------
    def reducer_for(self, setting: str | None, obs: "Observation | None" = None, hirise: bool = False) -> str:
        """Reducer name for one night: its own ``reducer:``, else ``reduce.reducer``;
        ``auto`` picks hirise for HiRISE frames, else from the wavelength setting
        (L/M -> crires_lm, K/H/J/Y -> pycrires)."""
        name = (obs.reducer if obs is not None and obs.reducer else None) or self.reduce.reducer
        if name != "auto":
            return name
        if hirise:
            return "hirise"
        band = band_of(setting)
        if band == "LM":
            return "crires_lm"
        if band in ("K", "H", "J", "Y"):
            return "pycrires"
        raise ConfigError(f"Cannot choose a reducer for setting {setting!r}; set 'reducer:' for this observation")

    def extraction(self) -> str:
        """planets | all_rows | both, as set for the reducer in use."""
        if self.reduce.reducer == "pycrires":
            ext = (self.extra.get("pycrires") or {}).get("extraction")
            if ext:
                return str(ext)
        return self.extract.extraction or "all_rows"

    def analysis_modes(self) -> list[str]:
        """Which extracted spectra 'sothis analyse' works on: planets and/or all_rows."""
        mode = self.analyse.spectra
        if mode == "auto":
            mode = self.extraction()
        return ["planets", "all_rows"] if mode == "both" else [mode]

    def planet_name(self, index: int = 0) -> str:
        """NASA Exoplanet Archive name of the index-th extracted planet."""
        names = self.planet_names()
        if index >= len(names):
            raise ConfigError(
                f"No planet name for extracted planet {index}: set 'analyse: planet_names:' "
                f"(one NASA Exoplanet Archive name per planet, e.g. ['bet Pic b', 'bet Pic c'])"
            )
        return names[index]

    def _extraction_order(self) -> list[str]:
        """whereistheplanet names in the order of the extracted files."""
        if self.reduce.reducer == "pycrires":
            given = (self.extra.get("pycrires") or {}).get("planets")
            if given:
                return [str(p) for p in given]
        return self.extract.planets or []

    def _named_planets(self) -> list[str]:
        """The planets named in the config: ``analyse.planet_names``, else ``target.planets``."""
        return self.analyse.planet_names or [f"{self.target} {p}" for p in self.planets]

    def _misplaced(self) -> tuple[str, str] | None:
        """First (extracted planet, name given to it) with different letters, or None."""
        for extracted, name in zip(self._extraction_order(), self._named_planets()):
            if extracted[-1:].lower() != name[-1:].lower():
                return extracted, name
        return None

    def planet_names(self) -> list[str]:
        """Archive names of the extracted planets, in file order.

        Planets that were extracted but are not named in the config get theirs
        from ``extract.planets`` (betapicc of target bet Pic -> bet Pic c).
        """
        names = list(self._named_planets())
        if self._misplaced():
            return names
        star = wip_system(self.target)
        for extracted in self._extraction_order()[len(names):]:
            if len(extracted) != len(star) + 1 or not extracted.lower().startswith(star):
                break
            names.append(f"{self.target} {extracted[-1].lower()}")
        return names

    def planet_index(self, planet: str) -> int:
        """File number of an extracted planet, given its letter or its name."""
        names = self.planet_names()
        want = str(planet).strip()
        found = [i for i, name in enumerate(names)
                 if (name[-1:].lower() == want.lower() if len(want) == 1 else plain_name(name) == plain_name(want))]
        if len(found) != 1:
            raise ConfigError(f"planet {want!r} is not one of the extracted planets ({', '.join(names)}). 'extract: planets:' "
                              "and 'analyse: planet_names:' list them, in the order of the extraction")
        wrong = self._misplaced()
        if wrong:
            raise ConfigError(f"the extracted planet {wrong[0]!r} is called {wrong[1]!r} in the config: 'analyse: planet_names:' "
                              "(or 'target: planets:') must list every extracted planet, in the order of 'extract: planets:'")
        return found[0]

    def retrieved_planet(self) -> int:
        """File number of the planet to retrieve: ``retrieve.planet``, else ``analyse.planet``, else the first."""
        planet = self.analyse.planet if self.retrieve.planet is None else self.retrieve.planet
        if planet is None:
            return 0
        return int(planet) if str(planet).isdigit() else self.planet_index(str(planet))

    def analysed_planets(self) -> list[int]:
        """File numbers of the planets to analyse: ``analyse.planet``, or every planet named in the config."""
        if self.analyse.planet:
            return [self.planet_index(self.analyse.planet)]
        return list(range(len(self._named_planets())))
