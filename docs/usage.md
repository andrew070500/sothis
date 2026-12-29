# Using SOTHIS

SOTHIS turns an ESO CRIRES+ download into planet spectra and cross-correlation
results with one command per stage. Everything about a target lives in one YAML
file (see [configuration.md](configuration.md)); every command takes that file.

## Commands

| command | what it does |
|---|---|
| `sothis init <config>` | writes a commented example config to fill in |
| `sothis check <config>` | reads the FITS headers, checks inputs, tools and the config; runs nothing |
| `sothis status <config>` | shows how far each observation got |
| `sothis reduce <config>` | reduces the raw frames with the reducer chosen in the config |
| `sothis extract <config>` | stellar PSF subtraction and extraction of planet / slit-row spectra |
| `sothis analyse <config>` | preprocess, merge, build models, cross-correlate, plot |
| `sothis run <config>` | `reduce`, then `extract`, then `analyse`, skipping finished work |

Options:

| option | commands | meaning |
|---|---|---|
| `--only OBS [OBS ...]` | reduce, extract, run | only these observation folders (e.g. `2022-04-11_M4368`) |
| `--clean` | reduce | delete the `raw/` and `extr/` folders SOTHIS made and start again (your ESO download is never touched) |
| `--force` | extract, analyse | redo work whose outputs already exist |
| `--steps STEP [...]` | analyse | run only these analysis steps (always in pipeline order) |
| `-j N`, `--jobs N` | reduce, extract, run | process N nights at the same time (see below) |
| `-v`, `--verbose` | all | more log output |
| `--version` | | print the version |

Exit codes: 0 success, 2 config or step error, 130 interrupted.

## A first run

```bash
sothis init betapic.yaml        # edit project, observations, planets, models
sothis check betapic.yaml       # fix whatever it reports
sothis run betapic.yaml
sothis status betapic.yaml
```

Every stage can be re-run safely, so after a failure just run the same
command again:

- **reduce** restarts each night at its first unfinished stage (markers in
  `extr/.reduction_state`); finished stages are skipped in seconds.
- **extract** skips nights whose spectra exist. A night whose extraction
  crashed part-way (marker `<night>/.extract_<mode>.running` still there) is
  extracted again from the start.
- **analyse** skips a step only if its output is newer than its inputs, so
  newly extracted nights, a new model or re-preprocessed spectra are picked up
  (merge, CCF and plots are redone as needed).

`--force` redoes finished work regardless.

## Mixing bands

One config can hold L/M and K/H/J nights together. With `reduce: reducer:
auto` (the default) each night is reduced with `crires_lm` (L/M), `pycrires`
(K/H/J/Y) or `hirise` (HiRISE frames), chosen from its FITS headers; a night's own `reducer:` overrides that.
`extract` skips the pycrires and HiRISE nights (their reducers write the spectra).
Preprocessing is done per night; merge and CCF combine all nights, whatever
their band, so the CCF models in `analyse.models` must cover all the
wavelength ranges.

## Many nights in parallel

List every night in the config (or use a pattern, `raw: ~/ESO/*`), then

```bash
sothis run betapic.yaml --jobs 4
```

reduces and extracts 4 nights at a time; with `run` each worker takes a night
from reduction straight into extraction, and the analysis runs once at the
end over all nights. Each night runs in its own process with its log in
`<project>/logs/<night>-<stage>-<time>.log`. The PSF subtraction is itself
multi-core, so each worker gets `SOTHIS_PROCESSES / N` processes (all cores
/ N by default) instead of every night using all cores. A failed night does
not stop the others; the summary at the end lists failures and their logs, and
re-running the same command resumes them. Memory is the usual limit (a few GB
per reducing night): start with a small N and increase it while watching RAM.

### Console output with several nights

With one night the console shows the full output, as before. With several
nights (or `--jobs`), each night's full output goes only to its log in
`<project>/logs/<night>-<stage>-<time>.log`, and the console gets one line
per finished step, with a rough estimate of the time left for that step:

```
[ 2024-09-19_M4368 ] reduce: Create master dark and initial trace wave (1/17) · ~48 min left
[ 2022-04-11_M4368 ] extract: PSF extracted from frame 59 (12/100) · ~21 min left
```

The estimate assumes the remaining stages or frames take as long as the
finished ones on average (molecfit stages are slower than most). `-v` shows
the full output of every night, prefixed with its name; `-q` gives the short
form for a single night too.

## Stages

### 1. reduce

**`crires_lm`** (CRIRES+ L and M bands). SOTHIS validates the download (target,
setting, A/B nodding pairs, matching darks), copies the frames it needs into
`<night>/raw`, writes the calibration SOF files and a restartable
`extr/reduce_cals.sh`, and runs it: darks, flats, trace and wavelength
calibration, nodding extraction and molecfit wavelength correction. The
per-frame `cr2res_util_calib_science_*_indiv_*.fits` products that the PSF
subtraction needs are made here. The log is `extr/reduction.log`.

If the download has an odd number of A/B frames or darks that do not match the
science DIT, `sothis check` reports it and the reduction applies the same fix
the validator offers (drops the unpaired frame, keeps darks with matching DIT
but different NDIT with a warning).

**`pycrires`** (K/H/J). Runs pycrires in its own Python environment
(`pycrires: python:` in the config). pycrires extracts the spectra itself, so
`sothis extract` is skipped for this reducer.

**`hirise`** (HiRISE H band). Runs hipipe, unmodified, which is installed with SOTHIS.
You give the list of star, companion and background frames and the processed daily
calibrations (see [configuration.md](configuration.md#hirise-only-for-hirise-nights)).
It works in resumable steps like the other reducers and writes the planet and
reference-fibre spectra itself, so `sothis extract` is skipped.

### 2. extract

Runs `sothis/extraction/PSF_subtraction_all_rows.py` in each night's `extr/`
folder. It models and subtracts the stellar PSF frame by frame and extracts:

- **`planets`**: an optimally extracted spectrum at each planet's predicted
  separation (from `whereistheplanet`) and one at the mirrored position on the
  other side of the star (the "anti" spectrum, used as a noise reference);
- **`all_rows`** (default): one spectrum per slit row, for a blind search and
  detection maps;
- **`both`**.

Outputs, in the night folder: `postavg_planet_spectrum_bgsub_nomodel_<i>.dat`
and `postavg_planet_spectrum_bgsub_anti_nomodel_<i>.dat` (planet `i`), and
`postavg_spectra_all_rows_bgsub_nomodel.dat` (all rows, with the row offset
`rho_px` as the fifth column). Some fit warnings per night are normal; see
[known_issues.md](known_issues.md#expected-warnings-during-psf-subtraction).

### 3. analyse

`sothis analyse` runs these steps in order; `--steps` picks a subset.

| step | what it does | output |
|---|---|---|
| `collect` | links each night's extracted spectra into the project | `spectra/<night>/` |
| `tellurics` | only with `cut_tellurics: true`: finds telluric lines in the stellar spectrum | `stars/<night>/` |
| `preprocess` | splits each spectrum into chunks at wavelength gaps, crops chunk edges, sigma-clips outliers, drops spectra with too few points (and cuts the telluric lines, if asked) | `spectra/<night>/*_preprocessed.csv` |
| `merge` | applies the velocity correction and merges all nights | `spectra/*_allspectra.parquet` (planets also `.csv`) |
| `model` | builds petitRADTRANS templates for `models:` entries given as species + VMR | `models/prt-flux_*.csv` |
| `subtract` | only with `subtract:` set: removes a molecule from the planet spectra | `spectra/minus-<X>/*.csv`; `results/<spectrum>_minus-<X>.csv`; `plots/<spectrum>_minus-<X>.png` |
| `ccf` | weighted cross-correlation of every spectrum with every model | `results/<spectrum>_<species>_<vmr>.ccf`; `results/ccf_map_<planet>_<species>_<vmr>/` for all rows |
| `plot` | CCF plots and the all-rows detection map | `plots/` |

**Velocity frames.** Planet spectra are shifted to the planet's rest frame
(barycentric + systemic + planet orbital velocity). All-rows spectra are a
blind search, so by default (`all_rows_frame: system`) only the barycentric and
systemic velocities are removed: a CCF peak at 0 km/s is the star, a peak
elsewhere is a candidate planet. `all_rows_frame: planet` applies the velocity
of the (first) analysed planet as well.

**One planet at a time.** With several planets extracted, `sothis analyse
betapic.yaml --planet c` (or `planet: c` under `analyse:`) runs the steps after
`merge` for that planet only. `merge` keeps all planets, so another one can be
analysed later without repeating it. An extracted planet that can't be merged
(no name or no orbit) stops the run only if it is analysed.

**Planet vs anti.** For planet spectra the plain file is the planet and the
`_anti_` file is the noise reference; the reported S/N uses the anti CCF
(`ccf_options: anti_SNR: true`). For all rows each row uses its mirror row
about the star as its anti spectrum.

**Models.** A model entry is either a ready csv (`file`) or `species` + `vmr`
to build with `create_model_prt.py` (petitRADTRANS, needs its opacity data).
Built models are cached in `models/` and reused.

<a id="night-weights"></a>**Night weights.** `ccf_options: night_weights` sets how much each observation
counts in the CCF of a planet spectrum. `sensitivity` and `likelihood` print each
observation's share: check that no single night takes almost all of it.

- `equal` (default): all the same. The safest choice when the errors or the flux
  scale of some nights can't be trusted.
- `sensitivity`: nights in which a planet would show up better count more. With
  `anti_SNR: false` there is no other side, and the weights come from the planet
  spectrum itself.
- `likelihood`: works pixel by pixel instead of night by night. A night with a wrong
  flux scale or far too small errors can dominate. The `ccf` column is then the
  strength of the signal divided by its error, not a correlation coefficient.
- `snr`: raises noise peaks too.

Results of the last three get their own names, for example
`<spectrum>_likelihood-weights_H2O_<vmr>.ccf`. All of them work with every `noise`
setting and with `subtract`. The factors of `subtract` do not depend on the
weights: they make the ordinary CCF of each night zero, so with `likelihood` a
little of the subtracted molecule can remain in its check CCF.

**Subtracting a molecule.** Water hides weaker molecules such as CH4 and NH3.
With `subtract: [H2O]`, SOTHIS scales the water template with one factor per
night and subtracts it. The factor is solved so that the water CCF of that night
is zero at the planet's velocity; nothing has to be tuned by hand. Then:

1. the unsubtracted spectra are cross-correlated with the H2O models only (this
   also gives the night weights): `<spectrum>_H2O_<vmr>.ccf`
2. the subtracted spectra are cross-correlated with every model:
   `<spectrum>_minus-H2O_CH4_<vmr>.ccf`
3. among those, `<spectrum>_minus-H2O_H2O_<vmr>.ccf` shows the water that is left.

The table `results/<spectrum>_minus-H2O.csv` lists the factor of each night, the
water S/N before and after, and the largest residual within 70 km/s. A night is
flagged `too much left` when that residual exceeds 5: the template's shape does
not match the data, which no factor can fix. The original and the anti spectra
are never changed, and all-rows maps are not subtracted.

## Project layout

```
<project>/
  2022-04-05_M4368/            one folder per night + setting (name from FITS headers)
    raw/                       the frames used, copied from your ESO download
    extr/                      reduction products, reduce_cals.sh, reduction.log
    postavg_*.dat, extract.log planet, anti and all-rows spectra
  spectra/<night>/             links to the extracted spectra + *_preprocessed.csv
  spectra/*_allspectra.parquet merged over nights (planets: also .csv)
  spectra/minus-<X>/           planet spectra with molecule X subtracted
  stars/<night>/               stellar spectrum and telluric mask (cut_tellurics only)
  models/                      petitRADTRANS templates
  results/                     .ccf files; ccf_map_<planet>_<species>_<vmr>/ (all rows)
  plots/  logs/
```

Observation folders are named `<UT date of the first science frame>_<setting>`.

## Environment variables

| variable | effect |
|---|---|
| `SOTHIS_PROCESSES` | caps the worker processes of the PSF subtraction and of the all-rows CCF map (default: number of cores) |
| `MOLECFIT_BACKEND`, `MF_WLC_MAX` | set from the config while the reduction runs; see [installation.md](installation.md#3-patched-molecfit-telluriccorr) |
| `MOLECFIT_PATCHED_LIB`, `MOLECFIT_IMAGE`, `CONTAINER_ENGINE` | where the patched molecfit library / container image is |

## Running the scripts by hand

The science scripts in `src/sothis/extraction/` and
`src/sothis/analysis/scripts/`, and `python -m sothis.analysis.preprocess` /
`merge`, can be run without the `sothis` command; each module's docstring shows
its command line. The functions are importable too, for example:

```python
from sothis.analysis.merge import merge_folder
from sothis.analysis.ccf_map import run_ccf_map
```
