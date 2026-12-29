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

## beta Pic c on the wrong side of the star (fixed 2026-12-24)

whereistheplanet gives the separation without a side. beta Pic c changes side
along its orbit, but it was always extracted on the side of beta Pic b. When it
is on the other side, older `postavg_planet_spectrum_bgsub_nomodel_<c>.dat` files
hold the opposite side, and the `_anti_` files hold planet c. Swap the two files,
or extract planet c again. beta Pic b, beta Pic d and the all-rows files are not affected.

## K band: only one nod position was used (fixed 2026-12-24)

The K/H/J reduction used nod A only, so half of the exposures were left out.
Both nod positions are now reduced and combined (`pycrires: nod: AB`). The first
wavelength correction, which compares every slit row of every exposure with the
telluric model, runs in parallel and gives the same result as pycrires.
Running `sothis reduce` again on a night that was finished with nod A adds
the steps of nod B and writes the final spectra again. The old spectra are
overwritten: copy them first if you want to keep them, or set `nod: A` to
leave the night as it is.

## K band: fixed limit on the errors removed (2026-12-23)

The CCF used to drop every K-band pixel with an error below 9e-6. Next to the
star the pycrires errors are about 1e-6, so almost every pixel was dropped there
and the few left made the star rows of the detection map very noisy. The K band
now uses the scatter between the exposures (the "additional error") without a
fixed limit; a pixel is never given less than half the median error of its 51
neighbours.

All-rows files of the K band need the scatter as a sixth column. Files written
before this date do not have it: the CCF then falls back to the pycrires errors.
To add it, only the last step has to be redone (the reduction is kept):
`--force all_rows_spectra` of the pycrires worker.

## Likelihood map: stretches with far too small errors (2026-12-23)

Some stretches of a night can have flux and errors that are many times too
small. `map_weights: likelihood` gave such a stretch almost all of the weight,
which hid real signals and made false peaks. Pixels with an error below 0.2
times the median error of their night are now left out.

That did not catch everything (2026-12-24). An order in which the star has almost
no light (for example in the CO2 band near 4.3 micron) can have normal looking
errors, and an order in which the fit of the star failed can have flux and errors
several times too small. Close to the star one such order can get half of the weight of
all nights. Preprocess now leaves out both kinds, for the CCFs and all maps
(`leave_out_bad_orders`). Only L and M nights are checked. Nights preprocessed
before need `--force`.

Still open: the likelihood assumes the model has the same strength in every
night. If it differs between nights or bands, the map is less sensitive. The same holds
for the planet spectra with `night_weights: likelihood`.

## K band: flux scale lost in pycrires (2026-12-23)

pycrires `remove_systematics(normalize=True)` divides every row of every order
by its scatter and does not multiply it back, so K spectra were not planet/star
contrasts and could not be compared with the L and M bands. The extraction now
multiplies the scatter back (`restore_row_scale: true`; `false` gives the old
units). K nights extracted before this need `--force planet_spectra` (only the
last two steps are redone).

## Wrong wavelengths in some L and M nights

**Symptom:** the planet's lines are weak or missing in one night although its
star looks fine.

**Cause:** the planet spectra take their wavelengths from the cr2res
trace-wave tables. A few orders, or all of them, can be off by more than the
width of a line. molecfit finds the right wavelengths on the star, but its result
is not used in the PSF subtraction.

**Fix in SOTHIS:** `analyse: check_wavelengths: true` (default) compares the
star with the telluric model of the night and corrects the wrong pieces in the
preprocess step. The extracted `.dat` files keep the original wavelengths, so
correct them too (`sothis.analysis.wavelength_check`) if you use them outside
SOTHIS.

## L and M: errors of the wrong size (fixed 2026-12-28)

The errors of an A-B exposure came from one of its two raw frames only, and did
not know that a raw frame is the mean of NDIT readouts. With NDIT = 1 they were
about 1.4 times too small; with NDIT readouts they were too large by
the square root of NDIT / 2. The variances of both raw frames are now added
and each is divided by its NDIT, read from the header (`ESO DET NDIT`). With
NDIT = 1 nothing is divided; if the keyword is missing or not a positive
number, NDIT = 1 is used and a warning says so.

Errors matter for weights, likelihoods and fits; an S/N measured from the
scatter of a CCF hardly depends on them. They hold the photon and read noise only, so
the real scatter can still be larger (`analyse: errors: scatter`).
Nights extracted before keep the old errors until `sothis extract --force`,
followed by `sothis analyse --force`.

## K, H, J: errors not moved with the flux (fixed 2026-12-28)

pycrires `fit_gaussian` moves every order along the slit so that the star is in the
middle, but it moves only the flux. The errors stayed where they were, so
each slit row had the errors of another row, on one side of the star too small and
on the other too large. The errors are now moved by the same distance (the variance is
interpolated between rows). If a pycrires version moves them itself, SOTHIS
sees that and leaves them alone.

Nights reduced before don't need a new reduction: the errors are moved when the
star and planet spectra are made. Redo only those last steps with `--force star_spectrum_combined` of
the pycrires worker (with one nod position: `--force star_spectrum`), then `sothis analyse --force`.
This needs the folders `custom_extract_2d` and `fit_gaussian` of the reduction; without them a
warning says that the errors were left as they are.

## L and M: bad pixels of most orders were lost (fixed 2026-12-28)

The bad pixel search per order (`cr2res_util_bpm_create --bpm_method=ORDER`) started a new
mask for every order, so only the bad pixels of the last order of each detector
were kept. Now those of all orders are. The mask is made early in the reduction, so
to use it for a night reduced before, run `sothis reduce --clean`, `sothis extract --force` and
`sothis analyse --force`.

## L and M: single exposures are not divided by the flat

The reduction makes a normalised flat, but the single A-B exposures that the PSF
subtraction uses are not divided by it. `extract: apply_flat: true` does that, for the flux and
the errors, and leaves out the bad pixels of the flat. It is off by default, so
that spectra stay comparable with older ones. After changing it run `sothis extract --force` and
`sothis analyse --force`, for all nights that are combined.

## Star velocity: the value of beta Pic was used for every star (fixed 2026-12-28)

The velocity corrections (merge, CCF, detection maps) used 20.5 km/s, the
systemic velocity of beta Pic, whatever the target. It is now a setting,
`target: systemic_velocity`. beta Pic does not need it and its results don't
change. For any other star every `sothis` command stops until it is set. Other stars analysed before
need `sothis analyse --steps merge ccf plot --force`: their planet and star lines were shifted by the difference
between the two velocities. SOTHIS does not look the velocity up.

## Planet velocity: the sign could turn around with a new download (fixed 2026-12-28)

The orbit came from the NASA Exoplanet Archive through petitRADTRANS, which saves it once per
installation. The archive holds arguments of periastron of the planet's orbit and of the star's, 180 degrees apart,
and petitRADTRANS takes every number from the paper with the smallest error. For beta Pic b a paper added in
October 2026 gives the star's angle, so installations that saved the planet after that shift its
spectra with the wrong sign. SOTHIS now has its own orbits of beta Pic b and c, each from one paper, and the
setting `target: orbits` for other planets. If you installed petitRADTRANS or deleted its `planet_data` folder since October 2026,
run `sothis analyse --steps merge ccf plot --force`. Older results of beta Pic b change by at most 0.3 km/s;
the velocity of beta Pic c changes by up to 6 km/s, because its old orbit mixed two papers.
