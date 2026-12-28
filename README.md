# SOTHIS

**S**elf-luminous exoplanets **O**bserved **T**hrough **H**igh-contrast
**I**maging and high-resolution **S**pectroscopy: CRIRES+ reduction, stellar
PSF subtraction and planet-atmosphere cross-correlation, run with one command
and one config file per target.

## Install

```bash
git clone https://github.com/andrew070500/sothis.git && cd sothis
python3 -m venv ~/venvs/sothis && source ~/venvs/sothis/bin/activate   # Python >= 3.11; conda also works
pip install -e ".[all]"          # or only what you need: .[crires_lm], .[extract], .[analyse]
# pycrires (K/H/J) and hipipe (HiRISE) are always installed with it
```

Full setup (ESO tools, patched molecfit, container, petitRADTRANS):
[docs/installation.md](docs/installation.md). Known issues and expected
warnings: [docs/known_issues.md](docs/known_issues.md).

The reducer is chosen per night from its FITS headers (`reduce: reducer: auto`, the default), or set in the config:

| reducer | data | status | needs | spectra made by |
|---|---|---|---|---|
| `crires_lm` | CRIRES+ L/M | works | esorex + cr2res + molecfit | `sothis extract` (PSF subtraction) |
| `pycrires` | CRIRES+ K/H/J | works, being tested | nothing else (pycrires is installed with SOTHIS) | the reducer itself (extract is skipped) |
| `hirise` | HiRISE H band | works, checked on 7 reference nights; needs the right background frames | frame list, calibrations and star models, set in `hirise:` ([hipipe](https://gitlab.lam.fr/hirise/pipeline) is installed with SOTHIS) | the reducer itself (extract is skipped) |

`sothis reduce` with `crires_lm` also needs ESO's `esorex` with the cr2res and molecfit
recipes (pyesorex/pycpl are not needed). `sothis check` says what is missing.

## Use

```bash
sothis init betapic.yaml          # writes a commented config; fill in project + observations
sothis check betapic.yaml         # reads FITS headers, checks inputs and tools, runs nothing
sothis run betapic.yaml           # reduce -> extract -> analyse
sothis retrieve betapic.yaml      # free retrieval with BeAR (optional install, docs/retrieval.md)
sothis status betapic.yaml        # how far each observation got
```

Each step can also run alone and only for some nights:

```bash
sothis reduce  betapic.yaml --only 2022-04-05_M4368
sothis extract betapic.yaml --force
sothis analyse betapic.yaml --steps merge ccf    # steps: collect tellurics preprocess merge model subtract ccf plot
```

Re-running a command resumes it: the reduction script restarts at its last
unfinished stage, and extract/analyse skip outputs that already exist unless
`--force` is given. `sothis reduce --clean` rebuilds `raw/` and `extr/` from
scratch. It deletes only folders SOTHIS made and never touches your ESO
download.

## What goes where

```
<project>/
  2022-04-05_M4368/            one folder per night + setting (name from FITS headers)
    raw/                       the frames used, from your ESO download
    extr/                      reduction products, reduce_cals.sh, reduction.log
    postavg_*.dat, extract.log planet and anti-planet spectra
  spectra/<night>/             links to the extracted spectra + *_preprocessed.csv
  spectra/*_allspectra.parquet merged over nights (planets: also .csv)
  stars/<night>/               stellar spectrum and telluric mask (cut_tellurics only)
  models/                      petitRADTRANS templates built by the model step
  results/                     <spectrum>_<species>_<vmr>.ccf; ccf_map_<planet>_<species>_<vmr>/ (all_rows)
  plots/  logs/
```

## Documentation

- [docs/installation.md](docs/installation.md): Python environment, ESO tools, patched molecfit, pycrires
- [docs/usage.md](docs/usage.md): commands, what each stage does, project layout
- [docs/configuration.md](docs/configuration.md): every config key with its default
- [docs/known_issues.md](docs/known_issues.md): expected warnings and known problems
- [examples/betapic.yaml](examples/betapic.yaml): a complete example config

## Where the science code is

| Step | Code |
|---|---|
| reduce | `sothis/adapters/crires_lm/` (CRIRES+ L/M: bundled CRIRES_LM workflow by Ansgar Wehrhahn, GPL-3.0) or `sothis/adapters/pycrires/` (K/H/J) |
| extract | `sothis/extraction/PSF_subtraction_all_rows.py` (stellar PSF subtraction) with `extract.py` (PSF and extraction helpers) and `whereistheplanet` (planet positions) |
| analyse | `sothis/analysis/`: `preprocess.py`, `merge.py`, `ccf_map.py` (all rows), `plot.py`; `sothis/analysis/scripts/`: `create_model_prt.py` (petitRADTRANS model), `weighted_ccf_refactored.py` (weighted CCF), `locate_telluric_lines.py`; shared helpers in `sothis/analysis/utils/` |

`sothis analyse` works on the spectra the extraction made: `planets` (one
spectrum per planet plus its `_anti_` partner, cross-correlated with
`weighted_ccf_refactored.py`), `all_rows` (one spectrum per slit row, turned
into a detection map by `sothis/analysis/ccf_map.py`), or both.

The scripts in `sothis/extraction/` and `sothis/analysis/scripts/` can also be
run by hand; each one's docstring shows the command line.

## Development

```bash
pip install -e ".[all,dev]"
python -m pytest -q tests
```

Bug reports and pull requests are welcome through GitHub issues.

## Credits

The PSF-subtraction code is by Markus Janson, with parts by Ansgar Wehrhahn,
Gayathri Viswanath, Alexis Brandeker and Jayshil Patel, and major parts by
Andrea Barone. The CRIRES+ L/M reduction is built on Ansgar Wehrhahn's
CRIRES_LM workflow and ESO's cr2res and molecfit pipelines. Planet positions
come from `whereistheplanet` (Jason Wang); models from petitRADTRANS;
the K/H/J reducer uses pycrires (Tomas Stolker).

## License

SOTHIS is released under the GNU General Public License v3.0 or later (see
`LICENSE`). It includes the CRIRES_LM reduction workflow by Ansgar Wehrhahn
(GPL-3.0, `src/sothis/adapters/crires_lm/workflow/LICENSE`) and
`whereistheplanet` by Jason Wang (BSD-3-Clause,
`src/sothis/extraction/whereistheplanet/LICENSE`), which keep their own licences.
