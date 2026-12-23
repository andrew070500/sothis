# Known issues and expected messages

## molecfit hangs in the wavelength fit (telluriccorr 4.3.3)

**Symptom:** reduction stage 13 (`molecfit_model` on the sky spectrum) sits at
100 % CPU, prints nothing and starts no LBLRTM. It happens only with the
wavelength fit on (`FIT_WLC=1`, as the CRIRES_LM workflow uses), typically in
the fourth fit pass, on macOS and Linux alike.

**Cause:** in `telluriccorr-4.3.3/src/mf_convolution.c` (around lines 347-401)
a `while` loop fills model rows whose wavelength is 0 by extrapolating from
the first or last valid row. The wavelength coefficients have no limits, so a
trial step of the fit can move the model grid off a chip entirely; then every
row is 0 (or the zero rows are not contiguous with a chip edge) and the loop
never terminates.

**Fix in SOTHIS:** `telluriccorr-4.3.3-sothis.patch` replaces the loop with a
single pass (interior gaps interpolated, edge gaps extrapolated with the local
dispersion, chips with fewer than two valid rows left at zero so the fit
rejects that trial step) and adds the optional `MF_WLC_MAX` bound on the
wavelength coefficients. See [installation.md](installation.md#3-patched-molecfit-telluriccorr)
for the native macOS build and the container. The issue should also be
reported upstream to ESO.

## EXPTIME missing after `cr2res_util_calib --collapse`

`cr2res_util_calib --collapse=MEDIAN` writes the collapsed A/B frames without
`EXPTIME`. `cr2res_obs_nodding` then logs "Property EXPTIME not found" and
uses MJD = -1 for the barycentric correction. The original CRIRES_LM workflow
has the same problem. SOTHIS's reduction script runs
`workflow/tools/cr2res_util_copy_keywords.py` after each collapse to copy
`EXPTIME` (with its numeric type) from the first raw frame of that nod
position. Products made before this fix lack the keyword.

## Expected warnings during PSF subtraction

`sothis extract` runs the original PSF-subtraction code, which prints warnings
such as:

- `[WARNING]: Impossible to fit N Gaussians`
- `[WARNING]: Impossible to fit cubic function to PSFs`
- `[WARNING]: 1D spline not computed`

They come from individual frames, orders or rows where a fit fails and that
part is skipped. A handful per night is normal; check the output only if they
appear for most frames.

## CCF: chunks dropped beyond 4000 nm

`weighted_ccf_refactored.py` discards spectral chunks whose wavelengths are all
above 4000 nm and whose flux standard deviation is below 1e-4 (printed as
"discarded (wavelength > 4000 nm and flux std = … < 1e-4)"). These are
saturated/flat telluric regions in the M band; dropping them is intended.

## All-rows CCF map: rows without a mirror row

For the all-rows detection map each slit row uses its mirror image about the
star row as the independent "anti" (noise) spectrum. Rows whose mirror row is
outside the extracted range (or the star row itself) use themselves as anti.
A `NOTE` lists them; their anti S/N is not independent and not directly
comparable with the other rows.

## Nights crossing 00:00 UT

Observation folders are named after the UT date of the **first** science
frame plus the setting (e.g. `2022-04-11_M4368` for frames from 00:30 UT on
11 April). `RawDataset.name` in the summer-code API still builds the name from
all science dates, so a night that crosses 00:00 UT gives a set of two dates
there; the `sothis` command uses the first-frame date and is not affected.

## Other open points

- `sort_files.py` (CRIRES_LM workflow) clears its `raw/` copy inside the loop
  over the ESO association XML files, so a download with several XML files
  may keep only the last association. Check multi-XML downloads.
- The reduction copies the raw frames into `<night>/raw`; for very large
  nights links would save space.

## L/M planet side (fixed 2026-12-21)

Before this fix, L/M extractions (PSF_subtraction_all_rows.py) wrote the
spectrum from the wrong side of the star as the planet (planet and `_anti_`
swapped, all-rows `rho_px` sign flipped relative to the pycrires K nights).
Nights extracted earlier are fixed in place, once, without a new PSF
subtraction:

    python -m sothis.extraction.planet_side <project folder> --dry-run
    python -m sothis.extraction.planet_side <project folder>
    sothis analyse <config>.yaml --steps collect preprocess merge ccf plot --force

## K band: fixed limit on the errors removed (2026-12-23)

The CCF used to drop every K-band pixel with an error below 9e-6. Next to the
star the pycrires errors are about 1e-6, so almost every pixel was dropped there
and the few left made the star rows of the detection map very noisy (up to 80
times on 2025-09-30_K2148). The K band now uses the scatter between the
exposures (the "additional error") without a fixed limit; a pixel is never
given less than half the median error of its 51 neighbours.

All-rows files of the K band need the scatter as a sixth column. Files written
before this date do not have it: the CCF then falls back to the pycrires errors.
To add it, only the last step has to be redone (the reduction is kept):
`--force all_rows_spectra` of the pycrires worker.
Spectra without this column, such as 2024-10-21_K2166, keep their own errors.

## Likelihood map: stretches with far too small errors (2026-12-23)

2025-09-30_K2148 has flux and errors 20-40 times too small at 2002-2015 nm (a smaller case: 2025-09-30_M4266 at
3479-3502 nm). `map_weights: likelihood` gave this stretch 99.9% of the weight: planet b disappeared and a false peak of
S/N 17 showed up. Pixels with an error below 0.2 times the median error of their night are now left out.

Still open: the likelihood assumes the model has the same strength in every night. In K2148 planet b's H2O is about
10 times weaker than in L and M (cause unknown), so with the K band included the map is safe but less sensitive
(planet b, 2025: 8.2 with K, 10.6 without).

## K band: flux scale lost in pycrires (2026-12-23)

pycrires `remove_systematics(normalize=True)` divides every row of every order by its scatter and does not multiply it
back. K spectra were therefore not planet/star contrasts: planet b's H2O came out at 0.03 (K2148) and 0.12 (K2192) of
the model instead of the 0.3 seen in L and M. The extraction now multiplies the scatter back (`restore_row_scale: true`;
`false` gives the old units). After that both nights give 0.32. K nights extracted before this need
`--force planet_spectra` (only the last two steps are redone); the planet CCFs hardly change, the maps do.
