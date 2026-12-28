# Installation

SOTHIS is a Python package plus a few external programs (ESO's `esorex` with the
cr2res and molecfit recipes) that the CRIRES+ L/M reduction calls. Run
`sothis check <config.yaml>` at any point: it reports what is missing without
running anything.

## 1. Python environment

SOTHIS needs Python 3.11 or newer; conda is not required. A plain virtual
environment works:

```bash
python3 -m venv ~/venvs/sothis
source ~/venvs/sothis/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
```

With conda instead:

```bash
conda create -n sothis python=3.12
conda activate sothis
pip install -e ".[all]"
```

If the machine's `python3` is older than 3.11, get a newer interpreter from
the module system (`module load python/3.12`), `pyenv`, or `uv`
(`uv venv --python 3.12 ~/venvs/sothis`).

The CRIRES_LM workflow's own Python recipes (sky combination, bad-pixel maps,
slit curvature, molecfit preparation) run through SOTHIS's built-in runner,
so ESO's `pyesorex` and `pycpl` (which need CPL >= 7.4 and ESO's package
index) are **not** required. To use pyesorex anyway, install it with
`pip install -e ".[pyesorex]" --extra-index-url https://ftp.eso.org/pub/dfs/pipelines/libraries`
and set `SOTHIS_USE_PYESOREX=1`.

This also installs [pycrires](https://github.com/tomasstolker/pycrires) (K/H/J) and
[hipipe](https://gitlab.lam.fr/hirise/pipeline) (HiRISE) in the same environment. hipipe
comes from its git repository, so pip needs `git` and a connection to gitlab.lam.fr. Its
version is pinned in `pyproject.toml`, so an update of hipipe cannot change results
unnoticed. pip leaves out four large data files of hipipe; the first HiRISE reduction
downloads them with `git-lfs` and checks their checksums, so it needs `git-lfs` and a
connection once (macOS: `brew install git-lfs`; conda: `conda install git-lfs`).

The extras can also be installed separately:

| extra | for | packages |
|---|---|---|
| `crires_lm` | `sothis reduce` with the CRIRES+ L/M reducer | scikit-image (plus esorex, installed separately) |
| `extract` | `sothis extract` (PSF subtraction, planet positions) | pandas, lmfit, h5py, orbitize |
| `analyse` | `sothis analyse` (models, CCF) | pandas, petitRADTRANS, pybaselines, pyperclip, PyAstronomy, astroquery, pyarrow |
| `retrieve` | `sothis retrieve` (free retrieval), optional and not in `all`; also needs BeAR, see [retrieval.md](retrieval.md) | pandas, h5py, pyarrow, pybaselines, nautilus-sampler, corner |
| `dev` | tests and linting | pytest, black, ruff, pre-commit |

**petitRADTRANS** compiles Fortran code when it is installed, so it needs a
working `gfortran`. On macOS use Homebrew's (`brew install gcc`) and make sure
it comes first on `PATH`; other gfortran builds (for example the one shipped
with the MESA SDK) have been seen to break the build.

The reduction script calls plain `python` for its helper tools. `sothis reduce`
puts a `python` link to its own interpreter first on `PATH`, so nothing extra
is needed when you run through `sothis`. If you run the generated
`reduce_cals.sh` by hand, activate the environment first.

## 2. ESO pipeline tools (CRIRES+ L/M reducer)

The `crires_lm` reducer needs `esorex`, the cr2res recipes and the molecfit
recipes (molecfit 4.4.4, telluriccorr 4.3.3).

**macOS (Homebrew):** install ESO's pipelines following ESO's Homebrew
instructions (<https://www.eso.org/sci/software/pipelines/>), for example the
`esopipe-cr2re-recipes` and `esopipe-molecfit-recipes` formulae. SOTHIS finds
the molecfit recipes in `$(brew --prefix)/lib/esopipes-plugins` by itself; set
`reduce: molecfit_plugins:` in the config only if they live elsewhere.

**Linux:** install `esorex`, `esopipe-cr2re` and `esopipe-molecfit` from ESO's
RPM repositories, or use the container below.

Avoid mixing ESO libraries from different package managers (for example
MacPorts and Homebrew) through `CPL_PLUGIN_PATH`; SOTHIS sets
`PYESOREX_PLUGIN_DIR` itself while it runs.

## 3. Patched molecfit (telluriccorr)

telluriccorr 4.3.3 can loop forever during the molecfit wavelength fit (see
[known_issues.md](known_issues.md)). SOTHIS ships a patch and two ways to use it.
The backend is chosen with `reduce: molecfit_backend:` in the config (exported
as `MOLECFIT_BACKEND` while the reduction runs):

| backend | what runs molecfit |
|---|---|
| `auto` (default) | on macOS ARM: `native-patched` if the patched library is built, otherwise `container`; elsewhere the installed molecfit |
| `native-patched` | the installed (Homebrew) molecfit with the patched `libtelluriccorr`, loaded through `DYLD_LIBRARY_PATH`; Homebrew itself is not changed |
| `container` | the patched Linux image via Podman (or Docker) |
| `native`, `homebrew-clean` | the unpatched installed molecfit (for testing; may hang) |

### macOS: build the patched library

```bash
bash src/sothis/adapters/crires_lm/molecfit_patched/build_macos.sh
```

It needs Homebrew `cpl@7.4`, `libcext`, `cfitsio`, `telluriccorr` and the Xcode
command-line tools. It downloads telluriccorr 4.3.3 (or reuses the copy in the
Homebrew cache), checks its SHA-256, applies `telluriccorr-4.3.3-sothis.patch`
and writes `molecfit_patched/lib/libtelluriccorr.1.dylib`. Set
`MOLECFIT_PATCHED_LIB` to use a library in another folder.

### Linux / any platform: Podman container

```bash
cd src/sothis/adapters/crires_lm/container
podman build --platform linux/amd64 -t sothis-crires-lm-molecfit:latest .
podman build --platform linux/amd64 -f Containerfile.patched -t sothis-crires-lm-molecfit:patched .
```

The first image installs ESO's Fedora RPMs; the second rebuilds telluriccorr
with the patch on top. The reduction uses `sothis-crires-lm-molecfit:patched`
(override with `MOLECFIT_IMAGE`, and the engine with `CONTAINER_ENGINE`). ESO
publishes x86_64 RPMs only, so on Apple silicon the image runs emulated and is
slow; prefer `native-patched` there.

### Bounding the wavelength fit

`reduce: mf_wlc_max:` (default `0.03`, exported as `MF_WLC_MAX`) bounds the
molecfit wavelength-solution coefficients to their start value ± this amount,
in units of half a chip width (0.03 ≈ 30 px). It only has an effect with the
patched telluriccorr; leaving it unset gives ESO's unbounded behaviour.

## 4. pycrires reducer (CRIRES+ K/H/J)

pycrires (<https://github.com/tomasstolker/pycrires>) is installed with
SOTHIS and needs no settings. To use one from another environment, point SOTHIS at it:

```yaml
pycrires:
  python: ~/venvs/pycrires/bin/python   # or a conda env's bin/python
```

The pycrires reduction is resumable: each finished step leaves a marker in
`<night>/extr/.pycrires_state/`, a re-run continues at the first unfinished
step, and `sothis status` shows the steps as done/total.

## 5. Paths

Keep the project folder and the raw data on paths **without spaces**. esorex
SOF files break on spaces, and molecfit cannot unpack its GDAS atmosphere
profiles from such a path (it then silently falls back to an average
profile). `sothis check` and `sothis reduce` refuse a project path with a space.

## 6. Compressed ESO downloads

The ESO archive often delivers frames as `*.fits.Z`. esorex cannot read them,
so decompress each download folder once before reducing:

```bash
cd ~/ESO/2025-09-27 && uncompress *.fits.Z     # or: gzip -d *.fits.Z
```

`sothis check` and `sothis status` name any folder that still holds them.

## 7. Check the installation

```bash
python -m pytest -q tests
sothis check examples/betapic.yaml
```
