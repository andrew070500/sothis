# Configuration reference

One YAML file per target. Paths may start with `~` and are relative to the
config file otherwise. `sothis init <file>` writes a commented example
(the same as [examples/betapic.yaml](../examples/betapic.yaml)); unknown keys
are rejected with a message that lists the allowed ones.

## `target`

| key | default | meaning |
|---|---|---|
| `name` | required | star name as the NASA Exoplanet Archive knows it (e.g. `bet Pic`); used for velocities |
| `planets` | `[b]` | planet letters; the first one is used for planet velocity corrections |
| `systemic_velocity` | 20.5 for beta Pic, required for other stars | radial velocity of the star in km/s relative to the barycentre of the solar system, positive when it moves away from us. Used wherever spectra or models are shifted (merge, CCF, maps; all bands). Take it from the literature: it is not looked up. After changing it rerun `sothis analyse --steps merge ccf plot --force` |
| `orbits` | orbits of beta Pic b and c built in | orbit used for a planet's velocity, see below |

SOTHIS has the orbits of beta Pic b and c ([orbits.yaml](../src/sothis/data/orbits.yaml), each from one paper).
For any other planet it takes the orbit from the NASA Exoplanet Archive through petitRADTRANS, and warns: the archive
does not say if an argument of periastron is the planet's or the star's, 180 degrees apart, and
the wrong one turns the sign of the planet's velocity around. Better give the orbit yourself, all from one paper:

```yaml
target:
  name: my star
  systemic_velocity: 22.7
  orbits:
    my star b:
      period: 8600                 # days
      eccentricity: 0.1
      inclination: 89              # degrees
      argument_of_periastron: 20   # degrees
      omega_of: star               # whose angle the paper gives: star or planet
      periastron_time: 2456656     # Julian date
      star_mass: 1.8               # solar masses
      planet_mass: 9               # Jupiter masses
```

(The numbers are only an example.) A velocity is positive when the planet moves away from us. After changing the orbit
rerun `sothis analyse --steps merge ccf plot --force`.

## `project`

Folder SOTHIS writes everything into; created if missing. Must not contain
spaces (esorex and molecfit break on them).

## `observations`

A list, one entry per night and wavelength setting.

| key | default | meaning |
|---|---|---|
| `raw` | | the folder downloaded from the ESO archive (FITS + XML); only read |
| `name` | from headers | observation folder name, `<UT date of first science frame>_<setting>` |
| `setting` | from headers | needed if the download holds several settings |
| `exposure_time` | from headers | DIT to use if the download holds several |
| `skip` | `false` | `true`: leave this observation out of reduce/extract (it can still be analysed) |
| `reducer` | `reduce.reducer` | reducer for this night only (overrides the global one) |

An entry with only `name` refers to a night already reduced into the project.

`raw` may be a pattern such as `~/ESO/*` or `~/ESO/2022-*`: every matching
folder becomes one observation, with the entry's other keys (e.g. `setting`)
applied to each. `name` cannot be combined with a pattern.

## `reduce`

| key | default | meaning |
|---|---|---|
| `reducer` | `auto` | `auto` (per night from the FITS headers: HiRISE frames -> `hirise`, else L/M -> `crires_lm`, K/H/J/Y -> `pycrires`), or one reducer for all nights: `crires_lm`, `pycrires`, `hirise` |
| `molecfit_backend` | `auto` | `auto`, `native-patched`, `container`, `native`, `homebrew-clean`; see [installation.md](installation.md#3-patched-molecfit-telluriccorr) |
| `mf_wlc_max` | `0.03` | bound on the molecfit wavelength coefficients, in half-chip widths |
| `gdas_profile` | `auto` | molecfit `GDAS_PROFILE`: `auto` downloads the night's atmosphere profile (monthly average if offline); `none` asks for the monthly average. Keep `auto`: with the ESO molecfit 4.3 on Linux, `none` made the stellar fit fail (error 15) on nights that pass with `auto`, and `auto` already falls back to the monthly average when the download fails |
| `molecfit_plugins` | found under Homebrew | esorex molecfit plugin folder |
| `clean` | `false` | same as `sothis reduce --clean` |

## `pycrires` (only for `reducer: pycrires`)

| key | default | meaning |
|---|---|---|
| `python` | | the Python interpreter of the environment where pycrires is installed |
| `extraction` | follows `extract.extraction` | `planets`, `all_rows` or `both` |
| `nod` | `AB` | nod positions to use: `AB` reduces both and combines them at the end (weights 1/error²), `A` or `B` uses one. A night that was reduced with nod A only keeps its finished steps; the steps of nod B are added and the final files are written again |
| `processes` | `0` | parallel processes of the first wavelength correction; `0` takes `SOTHIS_PROCESSES`, else half of the cores |

Other worker options and their defaults are in `DEFAULTS` in
`src/sothis/adapters/pycrires/worker.py`.

## `hirise` (only for HiRISE nights)

`auto` recognises HiRISE frames (`ESO INS MODE = HIRISE`) and sends them here. The
rest of the config stays as for the other bands:

```yaml
observations:
  - raw: ~/ESO/2024-11-28_HiRISE   # star, companion and background frames
    name: 2024-11-28_H1567         # needed if raw holds backgrounds of other nights
hirise:
  config: ~/hirise/{night}/config.yml
  calib: ~/hirise/{night}/calib
  models: ~/Models/Spectra
  parameters: {extract_window_star: 60, extract_window_comp: 60}
analyse:
  spectra: planets                 # HiRISE has no slit rows
```

HiRISE gives the spectrum of one planet and no slit rows, so analyse these nights with
`spectra: planets`. hipipe is installed with SOTHIS and runs unmodified. `{night}` in a
path is replaced by the observation folder name.

| key | default | meaning |
|---|---|---|
| `config` | required | hipipe `config.yml`: which frames are star, companion and background |
| `calib` | required | folder holding `final/` with the processed daily calibrations |
| `models` | required | folder holding `BT-NextGen/` |
| `sky` | | folder with SkyCalc files to reuse; hipipe downloads them if unset |
| `parameters` | hipipe defaults | hipipe `ReductionParameters`, e.g. `extract_window_star: 60` |
| `hipipe` | the installed one | only to use another version: a git checkout of hipipe (with its `git lfs` files) |
| `commit` | | refuse to run with another hipipe version |
| `python` | SOTHIS's own | only if hipipe's dependencies are in another environment |

The background frames listed in `config` matter most for a faint companion: a
different list, or only a few frames, changes its spectrum noticeably, while the
star hardly changes. Keep the list used for each reduction.

Each hipipe step leaves a marker in `<night>/extr/.hirise_state/`: `sothis status`
counts them and an interrupted night resumes at the first unfinished step. If the
background list or another input changed, the night is reduced again from the start.
Until the last step a copy of hipipe's data (about 1 GB) is kept there.

Star backgrounds need care too. SOTHIS stops if they were taken at more positions
than the star. Frames that contain light are not detected: on a night whose own
star backgrounds had light in them, the star was off by 7e-4 until clean frames of
another star replaced them. Their compressed ESO files are larger than those of
clean backgrounds of the same exposure time.

`..._nomodel_0.dat` is the planet and `..._anti_nomodel_0.dat` the REF0 fibre.
H-band files made before SOTHIS have these two names the other way round.
hipipe runs in `python`; its product is converted in SOTHIS's own Python, whose
numpy build sets the last digits (about 1e-15) of the spectra.

## `extract`

| key | default | meaning |
|---|---|---|
| `extraction` | `all_rows` | `planets` (optimal extraction at each planet and its mirror position), `all_rows` (every slit row), `both` |
| `planets` | target name + planet letters (bet Pic becomes `betapic`) | `whereistheplanet` names, e.g. `[betapicb, betapicc]` |
| `normalised_total_flux` | `true` | fit the 2D PSF spline against normalised total flux per column (`false`: against wavelength) |
| `uniform_knots` | `true` | spline knots on a uniform grid |
| `check_plots` | `false` | write diagnostic plots during PSF subtraction |
| `apply_flat` | `false` | L and M: divide flux and errors of the single exposures by the normalised flat of the night, and leave out its bad pixels. Rerun extract and analyse with `--force` after changing it |
| `script` | `PSF_subtraction_all_rows` | extraction script |

The older form `modes: [all]` or `modes: [betapicb, ...]` is still accepted.

## `analyse`

| key | default | meaning |
|---|---|---|
| `spectra` | `auto` | `auto` (follow the extraction), `planets`, `all_rows`, `both` |
| `planet_names` | `"<target> <planet>"` | NASA Exoplanet Archive names, one per extracted planet, in extraction order. Extracted planets missing here get their name from `extract: planets:` |
| `planet` | all named planets | the one planet to analyse, `b` or `bet Pic b`; `sothis analyse --planet b` does the same for one run. collect, preprocess and merge still handle every extracted planet; model, subtract, ccf and plot only this one. Without it, every planet in `planet_names` (or `target: planets:`) is analysed, each on its own |
| `cut_tellurics` | `false` | locate telluric lines in the stellar spectrum and cut them in preprocess |
| `subtract_star_lines` | `false` | fit the star's own lines (star and Earth's atmosphere) to every spectrum and subtract them in preprocess, before the CCF. Tested in the L and M bands only. Rerun preprocess, merge and ccf with `--force` after changing it |
| `check_wavelengths` | `true` | L and M nights: compare every piece of the star's spectrum (one detector and order) with the telluric model molecfit fitted that night. Pieces off by more than 6 km/s are corrected at the end of preprocess, for planet, anti and all rows, and listed in a warning and in `spectra/<night>/wavelength_check.json`. The extracted `.dat` files are not changed. Pieces with too few telluric lines are left as they are, unless most of the night is off. K, H and J nights reduced with pycrires: the star is compared with the sky model of the reduction, and a warning lists the parts that don't match; nothing is corrected |
| `leave_out_bad_orders` | `true` | L and M nights: preprocess leaves out orders (on one detector) in which the star has almost no light, or in which the errors are far smaller than the star's own noise allows because the fit of the star failed there. Decided once per night from the star's spectrum and all extracted spectra, so planet, anti and all rows lose the same wavelengths; a warning lists them. Nights preprocessed before need preprocess, merge and ccf with `--force` |
| `errors` | `extracted` | `extracted` (the errors that come with the spectra) or `scatter` (every spectrum's errors multiplied by one factor, so that they match the real scatter of its flux). With both, preprocess warns when scatter and errors differ by more than 1.5 times. The factor does not change the CCF of a night; it matters for likelihoods and retrievals. Rerun preprocess and merge with `--force` after changing it |
| `all_rows_frame` | `system` | velocity frame for all-rows spectra: `system` (barycentric + systemic only) or `planet` |
| `all_rows_skip` | `[]` | nights (`2025-09-30_K2148`) or bands (`K`) left out of the all-rows map only; the planet CCFs keep them |
| `models` | | list of CCF templates, each a csv path (or `{file: ...}`) or `{species: [...], vmr: [...]}` to build. Each planet uses only its own models: a file whose name ends in `_planet-<x>` (e.g. `_planet-b`, `_planet-betPicc`) or whose entry has `planet: bet Pic c` is used for that planet only; untagged files for every planet; species/VMR entries are built once per planet; `options: {radius: 1.2}` on an entry overrides `model_options` for it |
| `subtract` | | molecule(s) to remove from the planet spectra before the CCF (below) |
| `model_options` | | options for building models (below) |
| `preprocess_options` | | options for preprocess (below) |
| `merge_options` | | options for merge (below) |
| `ccf_options` | | options for the CCF (below) |
| `show` | `false` | open plots interactively |

### `subtract`

`subtract: [H2O]` removes water from the planet spectra and then cross-correlates
every entry of `models` with the result. The long form has more options:

```yaml
analyse:
  models: [<H2O csv>, <CH4 csv>, <NH3 csv>]
  subtract:
    models: [H2O]      # species of a 'models' entry, or a csv path
    nights: [H]        # band letters or night names; default all
    min_snr: 5
```

| key | default | meaning |
|---|---|---|
| `models` | required | templates to subtract: the species of an entry in `analyse.models` (`H2O`, or `H2O-CO` for a mixed one) or a model csv, e.g. a retrieval's best fit without the molecule you look for. The file name must contain `species-<X>` and `vmr-<Y>`, and the model needs a stellar flux column (`star_file`) |
| `nights` | all | band letters (`H`) or night names to subtract it from |
| `min_snr` | `5` | nights where the template is detected below this S/N are left as they are |
| `factors` | solved | `{<night>: <number>}`: use this factor instead of solving it (single template only) |

### `model_options` (petitRADTRANS models)

| key | default | meaning |
|---|---|---|
| `wl_range` | | `[min, max]` in nm |
| `T_int` | literature | planet temperature (K); 0 = literature value |
| `radius` | literature | planet radius (R_Jup); 0 = literature value |
| `log_g` | literature | surface gravity (cgs); 0 = literature value |
| `k_IR` | `0.005` | atmospheric IR opacity |
| `rot` | | rotational broadening v sin i (km/s); 0 = none |
| `epsilon` | `0.81` | limb-darkening coefficient for the rotational broadening |
| `star_file` | none | stellar spectrum, log(erg/cm²/s/Å) at 1 AU; without it the model has no stellar flux column |

### `preprocess_options`

| key | default | meaning |
|---|---|---|
| `std_treshold` | `4` | sigma for the iterative outlier clipping |
| `peak_width` | `2` | pixels removed left and right of each outlier |
| `crop_nm` | `0.8` | nm cropped from both ends of each chunk |
| `chunk_gap` | `1000` | a gap larger than this times the mean step starts a new chunk |
| `min_points` | `100` | spectra with fewer points after cleaning are dropped |

### `merge_options`

| key | default | meaning |
|---|---|---|
| `chunk_gap` | `1000` | a gap larger than this times the median step starts a new chunk |

### `ccf_options`

| key | default | meaning |
|---|---|---|
| `min_rv` | `0.5` | skip observations whose planet RV is below this fraction of the orbital semi-amplitude (planets frame only) |
| `vel_linspace` | `[-300, 300, 601]` | velocity grid in km/s (`numpy.linspace` arguments) |
| `err_weight` | `true` | also weight chunks by their noise |
| `anti_SNR` | `true` | S/N from the anti spectrum instead of the CCF wings |
| `night_weights` | `equal` | planet spectra only: `equal` (every observation counts the same), `sensitivity` (each observation by how much a fake planet raises its CCF, divided by its noise squared; both are measured on the other side of the star, so the weights do not depend on the planet), `likelihood` (every pixel counts by its own noise and the nights are added; assumes the model has the same strength in every night) or `snr` (H2O and CO: each observation by its own S/N squared; other species: by its S/N in the H2O reference). `snr` also raises noise peaks, because it favours the nights where the noise happens to peak. See [Night weights](usage.md#night-weights). Every choice except `equal` is part of the result names, so results do not overwrite each other |
| `noise` | `auto` | planet spectra only: `auto` (H2O and CO in beta Pic b: only the scatter on the other side of the star, because with such strong signals the wings can still hold signal; every other molecule, and every molecule in the other planets: `largest`), `largest` (the larger of the scatter on the other side of the star and in the wings of the planet's CCF, after subtracting the model's own side peaks) or `anti` (the previous definition: only the other side for H2O and CO, only the cleaned wings for other species). Rerun ccf with `--force` after changing it |
| `workers` | `SOTHIS_PROCESSES`, else all cores | all rows only: parallel processes |
| `pixel_scale_arcsec` | `0.056` | all rows only: arcsec per slit pixel, for the map axis |
| `center_row` | `0` | all rows only: row offset of the star |
| `map_weights` | `equal` | all rows only: `equal` (every observation counts equally, each scaled by its noise, same weights in all rows), `snr` (each row weights the observations by its own S/N squared, which raises noise peaks too), `sensitivity` (observations that respond more to a fake planet count more, which can also raise false peaks; takes twice as long) or `likelihood` (every pixel counts by its own noise and the nights are added; assumes the model has the same strength in every night; needs `all_rows_frame: system`). Rerun ccf with `--force` after changing it |
