# Free retrieval (`sothis retrieve`)

Finds the atmosphere that fits the merged planet spectra best: the abundance of
every molecule, the temperature profile, the rotation and the velocity, each with
its uncertainty. The best fit is also written as CCF templates.

The spectra come from [BeAR](https://github.com/NewStrangeWorlds/BeAR), used as an
emission model, which is what a self-luminous planet needs. BeAR's own
high-resolution likelihood is made for time series of transiting and close-in
planets, so SOTHIS does the rest: rotation, resolution, contrast with the star, the
filter, the likelihood and the sampling.

## Install

This part is optional and not included in `.[all]`. In the environment of SOTHIS,
from the SOTHIS folder:

```bash
pip install ./packaging/bear        # compiles BeAR, about 5 minutes on 4 cores
pip install -e ".[retrieve]"
sothis check betapic.yaml           # should say "Retrieval: ready"
```

Linux only. A GPU is not needed. The opacities are petitRADTRANS's line-by-line
files, the same ones the CCF templates use, so nothing else has to be downloaded.

## Run

Run `sothis analyse` with `spectra: planets` first (steps collect, preprocess and
merge are enough), add a `retrieve:` section to the config, then:

```bash
sothis retrieve betapic.yaml
```

Without a section everything has a default. An interrupted run continues where it
stopped. A finished run is kept unless you give `--force` or another `name:`.

```yaml
retrieve:
  name: all-bands            # results go to <project>/retrieval/all-bands
  species: [H2O__POKAZATEL, CO, 13CO]   # __ picks a line list if there are several
  skip: [H]                  # leave out bands or nights
  priors:
    log_g: 4.18              # a number fixes a parameter
    log_CO: [-10, -1]        # [lowest, highest]
    vsini: {mean: 20, error: 1}   # a measured value: Gaussian
```

| key | default | |
|---|---|---|
| `name` | `retrieval` | folder of this run |
| `planet` | `analyse: planet`, else the first | one planet: letter or name (`c`, `bet Pic c`), or its file number (0 = first); `sothis retrieve <config> --planet c` does the same. Give every planet its own `name` |
| `species` | `[H2O, CO]` | molecules, each with a free abundance |
| `profile` | `nodes` | `nodes`: temperature free at 7 pressures, never rising with height; `gradients`: the same freedom but a smooth curve, given by its slope at 7 pressures; `eddington`: `T_int` and `k_IR` as in the CCF templates |
| `clouds` | false | `true`: add one grey cloud (3 parameters); `power`: the same cloud, but its opacity changes with wavelength (4 parameters) |
| `priors` | {} | changes to the table below |
| `skip` | [] | nights or band letters to leave out |
| `skip_wavelengths` | [] | stretches to leave out in all nights, `[[from, to]]` in nm, e.g. where the star's other side shows leftovers |
| `flux_scale` | `night` | `all`: one flux scale for all nights |
| `flux_error` | 0.1 | how far the flux of a night may be off (0.1 = 10%); only used if `priors` has a `radius` |
| `free_flux` | [] | nights or band letters whose flux scale stays free although there is a `radius`: spectra with an uncertain brightness |
| `noise_factor` | 1 | the ln(likelihood) of the spectra is divided by its square, see below. One number, or one per band or night with `all` for the rest: `{all: 4, H: 10}` |
| `photometry` | [] | measured planet / star contrast in broad bands: a list of `{wavelengths: [nm, nm], contrast: , error: }`; needs a `radius` in `priors` |
| `limb_darkening`, `resolution` | 0.81, 100000 | |
| `star_file` | that of `analyse: model_options:` | spectrum of the star |
| `opacities` | petitRADTRANS's own setting | `input_data` folder of petitRADTRANS |
| `sampling` | 4 | use every 4th wavelength of the opacity files |
| `levels` | 60 | pressure levels between 100 and 1e-6 bar |
| `live_points`, `effective_samples` | 1000, 5000 | more = finer and slower |
| `cores` | half of the machine | models computed at the same time |
| `gpu` | false | use an NVIDIA GPU |
| `seed` | none | a number makes a run repeatable |

| parameter | default range | |
|---|---|---|
| `log_<species>` | -10 to -1 | log10 of the volume mixing ratio, the same at all heights |
| `T_bottom` | 1000 to 8000 K | `nodes`: temperature at 100 bar |
| `T_ratio_1` ... `T_ratio_6` | 0.3 to 1 | `nodes`: temperature of each node divided by the one below it |
| `T_1bar` | 500 to 5000 K | `gradients`: temperature at 1 bar |
| `T_gradient_1` ... `T_gradient_7` | 0 to 0.4 (1 to 3), 0 to 0.2 (4 to 7) | `gradients`: dlnT/dlnP at 100, 4.6, 0.22, 0.01, 4.6e-4, 2.2e-5 and 1e-6 bar, a straight line in between; 0 = constant temperature |
| `T_int`, `log_k_IR` | 500 to 3000 K, -4 to 0.5 | `eddington` |
| `log_g` | 3.5 to 5 | cm/s2 |
| `vsini` | 1 to 50 km/s | |
| `velocity` | -20 to 20 km/s | on top of the planet's calculated velocity |
| `radius` | not used | Jupiter radii; add it to `priors` to use it, see below |
| `log_P_cloud`, `log_k_cloud`, `f_sed` | -4 to 1.5, -4 to 2, 0 to 10 | cloud base [bar], opacity there [cm2/g], how fast it thins out above |
| `cloud_slope` | -4 to 0 | `clouds: power`: opacity ~ wavelength^slope, with `log_k_cloud` at 2500 nm. 0 is the grey cloud (grains larger than the wavelength), -4 very small grains |

## What is compared

Data and model go through the same filter (running mean over 301 pixels, weighted by
the errors), so only lines count and the continuum doesn't. Two things are not
trusted and are fitted for every model instead of being sampled:

- **Flux scale**, one per night. It absorbs errors of the flux calibration and the
  planet's radius, so the radius is not a parameter. Never negative. The depth of the lines then tells nothing: a
  model with lines that are too deep gets a planet that is too small. Check `flux_scale` in `nights.csv`: its square root is
  the radius in Jupiter radii. With `priors: {radius: [1.2, 1.8]}` the scale of every
  night has to be radius² within `flux_error`. Use this, and `clouds: true`, if the radius comes
  out wrong. It needs a `star_file` and spectra that are true planet / star contrasts, with the lines that the
  reduction weakened corrected.
- The filter also removes the planet's continuum, so nothing in the spectra tells how bright it is. If the brightness is known
  from images, give it as `photometry`. Each band is a box, compared where the spectra cover it. The mass is best used as a Gaussian
  prior on `log_g`.
- **Size of the errors**, one factor per piece of spectrum (one order on one detector).

The likelihood, with N pixels and that best factor, is `-N/2 ln(chi2/N)`.

## Results

In `<project>/retrieval/<name>/`:

| file | |
|---|---|
| `summary.json` | median, uncertainty and best fit of every parameter; `at_prior_edge` marks those the data don't limit within the prior |
| `posterior.csv` | the weighted samples |
| `corner.png`, `temperature.png` | the posterior |
| `fit.png` | gain in ln(likelihood) when the best fit is moved in velocity: one clear peak near 0 is the sign that the planet, and not noise, is fitted |
| `nights.csv` | flux scale, median planet / star contrast of the best fit (compare it with photometry), size of the real noise relative to the errors, and gain per night |
| `templates/` | best fit with all molecules, and with each one alone; use them in `analyse: models:` or `subtract:` |

## Limits

- Noise that is correlated between pixels is not modelled: the uncertainties are too small by some amount. To correct
  for it, move the best fit in velocity over the spectra of the star's other side with one flux scale of either sign, and take the
  scatter of `±sqrt(2 × gain in lnL)`. It is 1 for random noise. Use the value as `noise_factor`. This also gives `photometry` and
  Gaussian priors their proper weight.
- Lines weakened by the reduction are not corrected here.
- Scattering is not included: BeAR's solver used here (short characteristics) only takes absorption and emission. The
  cloud only absorbs, and its opacity is the same at all wavelengths or a power law: no features of a mineral. Rayleigh scattering is very weak at 1.4 to 5 µm; scattering by cloud particles may not be.
- The abundances don't change with height, and hydrogen and helium fill what the molecules leave.
- The star's spectrum is not shifted by its velocity relative to the planet.
- Above the hottest temperature of an opacity file (often 3000 to 3500 K) its last table is used. In a K-band
  test this changed the lines by less than 0.2%, because those layers lie below the ones that are seen.
- Templates exist only at the wavelengths of the data (plus 240 km/s).

## Speed

BeAR needs about 2.3 s for one spectrum of the H, K, L and M settings of CRIRES+
(240 000 wavelengths, 60 levels, 2 molecules) on one core at 2.3 GHz, and many run side
by side. A retrieval needs on the order of 100 000 of them. The time grows in
proportion to the wavelengths and the levels. The log says how long one model takes and
how many are done. `gpu: true` has not been tested yet.
