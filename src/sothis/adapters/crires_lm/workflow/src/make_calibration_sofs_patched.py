"""Script to prepare SOF files and shell script for reduction of raw CRIRES+ 
calibration files. This is part of a series of python scripts to assist with
reducing raw CRIRES+ data, which should be run in the following order:

    1 - make_calibration_sof.py             [reducing calibration files]
    2 - make_nodding_sof_master.py          [reducing master AB nodded spectra]
    3 - make_nodding_sof_split_nAB.py       [reducing nodding time series]
    4 - blaze_correct_nodded_spectra.py     [blaze correcting all spectra]
    5 - make_diagnostic_reduction_plots.py  [creating multipage PDF diagnostic]

The reduction approach for calibration data follows 'The Simple Way' outlined
in the data reduction manual: we only use the following three esorex commands: 
cr2res_cal_dark, cr2res_cal_flat, and cr2res_cal_wave. We prepare one SOF file
for each of these commands, and a single shell script to run the  commands one
after the other. It is assumed that all raw data is located in the same
directory and was taken by the same instrument/grating settings. 

We preferentially use the BPM generated from the flats, rather than the darks.
This is because in the IR the darks aren't truly dark due to thermal emission,
and this causes issues with the global outlier detection used by default in the
YJHK bands. As such, it is more robust to use the BPM generated from the flats
while also setting a high BPM kappa threshold when calling cr2res_cal_dark.
This ensures we only ever use the flat BPM, and our master dark isn't affected
by erroneous bad pixel flags.

While static trace wave files are inappropriate to use for extracting science
data, it is acceptable to pass them to cr2res_cal_flat as cr2res_cal_wave later
updates the tracewave solution in the working directory. Static detector
linearity files are appropriate so long as the SNR of our observations do not
exceed SNR~200.

Not all calibration files will necessarily be automatically associated with the
science frames when downloading from the ESO archive. In this case, they can be
downloaded manually by querying the night in question using a specific grating.
These calibrations are taken under the program ID 60.A-9051(A). For simplicity,
the settings for querying should be:
 - DATE OBS     --> YYYY MM DD (sometimes the night, otherwise morning after)
 - DPR CATG     --> CALIB
 - INS WLEN ID  --> [wl_setting]

The CRIRES specific archive is: https://archive.eso.org/wdb/wdb/eso/crires/form

Run as
------
python make_calibration_sofs.py [wl_setting]

where [wl_setting] is the grating setting, e.g. K2148.

Output
------
The following files are created by this routine, which by default contain:

dark.sof
    file/path/dark_1.fits         DARK
    ...
    file/path/dark_n.fits         DARK

flat.sof
    file/path/flat_1.fits         FLAT
    ...
    file/path/flat_n.fits         FLAT
    static/trace_wave.fits        UTIL_WAVE_TW
    file/path/dark_master.fits    CAL_DARK_MASTER

wave.sof
    file/path/wave_une_1.fits     WAVE_UNE
    ...
    file/path/wave_une_n.fits     WAVE_UNE
    file/path/wave_fpet_1.fits    WAVE_FPET
    ...
    file/path/wave_fpet_n.fits    WAVE_FPET
    static/trace.fits             UTIL_WAVE_TW
    file/path/flat_bpm.fits       CAL_FLAT_BPM
    file/path/master_dark.fits    CAL_DARK_MASTER
    file/path/master_flat.fits    CAL_FLAT_MASTER
    static/lines.fits             EMISSION_LINES

reduce_cals.sh:
    esorex cr2res_cal_dark  dark.sof --bpm_kappa=1000
    esorex cr2res_cal_flat  flat.sof --bpm_low=0.8 --bpm_high=1.2
    esorex cr2res_cal_wave  wave.sof
"""

""" Source: https://github.com/adrains/luciferase """

import numpy as np
import os
import glob
import shutil
import pandas as pd
from astropy.io import fits
from os.path import join
from pathlib import Path
from .sof import SofFile
from .reduction_files import ReductionFiles, IndividualFrameFiles

import argparse
import sys


# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def make_calibration_sofs(wl_setting, rawdir, outdir, target=None, exposure_time=None, overwrite=None):
    """
    Prepare SOF files and a reduction shell script for a set of raw CRIRES+
    calibration files. See the module docstring for full details.

    Parameters
    ----------
    wl_setting : str
        Wavelength/grating setting of CRIRES+, e.g. 'K2148'.
    rawdir : str
        Directory containing the raw data.
    outdir : str
        Directory to write the SOF files and reduction script into.
    target : str
        Name of the target found in the header.
    exposure_time : int, optional
        If given, filter nodding science frames by this exposure time.
    overwrite : bool or None, optional
        Controls what happens if 'outdir' already contains a previously
        generated 'reduce_cals.sh':
          - True  : always regenerate everything from scratch.
          - False : never regenerate; just return the existing script path.
          - None (default) : ask interactively (input()) if a previous
            run is detected and stdin is a terminal; regenerate otherwise.
        Regenerating keeps ``.reduction_state``, so finished stages are
        still skipped when the new script runs.

    Returns
    -------
    shell_script : str
        Path to the generated (or pre-existing, if not overwriting)
        reduction shell script.
    """
    os.makedirs(outdir, exist_ok=True)

    # -------------------------------------------------------------------
    # Check for an existing, previously-prepared reduction in this outdir
    # -------------------------------------------------------------------
    # This only decides whether to (re)generate the SOF files / shell
    # script below - it does not inspect or skip individual esorex/
    # pyesorex commands inside the generated script itself.
    shell_script = join(outdir, "reduce_cals.sh")

    if os.path.exists(shell_script):

        if overwrite is None:
            if sys.stdin is not None and sys.stdin.isatty():
                answer = input(
                    f"A reduction script already exists in '{outdir}'. Regenerate "
                    f"the SOF files and script (finished stages are kept)? [Y/n]: "
                ).strip().lower()
                overwrite = answer not in ("n", "no")
            else:
                overwrite = True

        if not overwrite:
            print(
                f"Keeping existing outputs in '{outdir}'; "
                f"not regenerating SOF files or reduction script."
            )
            return shell_script


    # -----------------------------------------------------------------------------
    # Write SOF files
    # -----------------------------------------------------------------------------

    cal_frames = _read(rawdir, wl_setting, target)
    
    science_exps_A, science_exps_B, is_dark, is_flat  = _check(cal_frames, exposure_time, target)
    
    files = ReductionFiles.from_output_directory(outdir)


    # -------------------------------------------------------------------------
    # Write SOF for dark calibration
    # -------------------------------------------------------------------------
    dark_sof_data = SofFile()

    for dark in cal_frames.loc[is_dark, "fn"]:
        # The "fn" column already contains the path returned by glob(), so do
        # not prepend rawdir a second time.
        dark_sof_data.append(Path(dark), "DARK")

    dark_sof_data.write(files.calibration.dark_sof)

    # -------------------------------------------------------------------------
    # Write SOF for flat calibration
    # -------------------------------------------------------------------------
    flat_sof_data = SofFile()

    for flat in cal_frames.loc[is_flat, "fn"]:
        flat_sof_data.append(Path(flat), "FLAT")

    flat_sof_data.append(
        files.calibration.master_dark,
        "CAL_DARK_MASTER",
    )
    flat_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    flat_sof_data.write(files.calibration.flat_sof)

    # -------------------------------------------------------------------------
    # Write SOF for trace-wave determination
    # -------------------------------------------------------------------------
    tracewave_sof_data = SofFile()
    tracewave_sof_data.append(
        files.calibration.flat_collapsed,
        "UTIL_CALIB",
    )
    tracewave_sof_data.write(
        files.calibration.tracewave_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOFs for combining science frames at nodding positions A and B
    # -------------------------------------------------------------------------
    combine_a_sof_data = SofFile()

    for exposure in science_exps_A:
        combine_a_sof_data.append(
            Path(exposure),
            "OBS_NODDING_OTHER",
        )

    combine_a_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    combine_a_sof_data.append(
        files.calibration.master_dark,
        "CAL_DARK_MASTER",
    )
    combine_a_sof_data.write(files.science.a_sof)

    combine_b_sof_data = SofFile()

    for exposure in science_exps_B:
        combine_b_sof_data.append(
            Path(exposure),
            "OBS_NODDING_OTHER",
        )

    combine_b_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    combine_b_sof_data.append(
        files.calibration.master_dark,
        "CAL_DARK_MASTER",
    )
    combine_b_sof_data.write(files.science.b_sof)

    # -------------------------------------------------------------------------
    # Write SOF for constructing the combined sky image
    # -------------------------------------------------------------------------
    combine_sky_sof_data = SofFile()
    combine_sky_sof_data.append(
        files.science.a_collapsed,
        "UTIL_CALIB",
    )
    combine_sky_sof_data.append(
        files.science.b_collapsed,
        "UTIL_CALIB",
    )
    combine_sky_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    combine_sky_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    combine_sky_sof_data.write(files.sky.combine_sof)

    # -------------------------------------------------------------------------
    # Write SOFs for bad-pixel-map creation
    # -------------------------------------------------------------------------

    # BPM based on the master dark.
    bpm_dark_sof_data = SofFile()
    bpm_dark_sof_data.append(
        files.calibration.master_dark,
        "UTIL_CALIB",
    )
    bpm_dark_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    bpm_dark_sof_data.write(files.bpm.dark_sof)

    # BPM based on the collapsed flat.
    bpm_flat_sof_data = SofFile()
    bpm_flat_sof_data.append(
        files.calibration.flat_collapsed,
        "UTIL_CALIB",
    )
    bpm_flat_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    bpm_flat_sof_data.write(files.bpm.flat_sof)

    # BPM based on the combined sky image.
    bpm_sky_sof_data = SofFile()
    bpm_sky_sof_data.append(
        files.sky.combined,
        "UTIL_CALIB",
    )
    bpm_sky_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    bpm_sky_sof_data.write(files.bpm.sky_sof)

    # SOF used to merge a newly created BPM into the accumulated dark BPM.
    bpm_merge_sof_data = SofFile()
    bpm_merge_sof_data.append(
        files.bpm.created,
        "UTIL_BPM_SPLIT",
    )
    bpm_merge_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    bpm_merge_sof_data.write(files.bpm.merge_sof)

    # -------------------------------------------------------------------------
    # Write SOF for flat extraction
    # -------------------------------------------------------------------------
    flat_extraction_sof_data = SofFile()
    flat_extraction_sof_data.append(
        files.calibration.flat_collapsed,
        "UTIL_CALIB",
    )
    flat_extraction_sof_data.append(
        files.calibration.tracewave,
        "UTIL_WAVE_TW",
    )
    flat_extraction_sof_data.append(
        files.calibration.master_dark,
        "CAL_DARK_MASTER",
    )
    flat_extraction_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    flat_extraction_sof_data.write(
        files.flat.extraction_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for normalized-flat creation
    # -------------------------------------------------------------------------
    norm_flat_sof_data = SofFile()
    norm_flat_sof_data.append(
        files.calibration.flat_collapsed,
        "UTIL_CALIB",
    )
    norm_flat_sof_data.append(
        files.flat.slit_model,
        "UTIL_SLIT_MODEL",
    )
    norm_flat_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    norm_flat_sof_data.write(
        files.flat.normalization_sof,
    )

    # -------------------------------------------------------------------------
    # Write updated A/B combination SOFs that include the normalized flat
    # -------------------------------------------------------------------------
    # At this point, combine_a_sof_data and combine_b_sof_data already contain
    # the raw observations, dark BPM, and master dark. Append the normalized
    # flat and write the enhanced versions to separate SOF files.
    combine_a_sof_data.append(
        files.flat.normalized_master,
        "CAL_FLAT_MASTER",
    )
    combine_a_sof_data.write(
        files.science.a_flat_sof,
    )

    combine_b_sof_data.append(
        files.flat.normalized_master,
        "CAL_FLAT_MASTER",
    )
    combine_b_sof_data.write(
        files.science.b_flat_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for sky extraction
    # -------------------------------------------------------------------------
    sky_extraction_sof_data = SofFile()
    sky_extraction_sof_data.append(
        files.sky.combined,
        "UTIL_CALIB",
    )
    sky_extraction_sof_data.append(
        files.calibration.tracewave,
        "UTIL_SLIT_CURV_TW",
    )
    sky_extraction_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    sky_extraction_sof_data.write(
        files.sky.extraction_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for creating a BPM from the sky extraction model
    # -------------------------------------------------------------------------
    bpm_extraction_sof_data = SofFile()
    bpm_extraction_sof_data.append(
        files.sky.combined,
        "UTIL_CALIB",
    )
    bpm_extraction_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    bpm_extraction_sof_data.append(
        files.sky.extraction_model,
        "UTIL_SLIT_MODEL",
    )
    bpm_extraction_sof_data.write(
        files.bpm.extraction_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for determining the slit curvature
    # -------------------------------------------------------------------------
    slit_curvature_sof_data = SofFile()
    slit_curvature_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    slit_curvature_sof_data.append(
        files.sky.combined,
        "UTIL_CALIB",
    )
    slit_curvature_sof_data.append(
        files.sky.extracted_1d,
        "UTIL_CALIB_EXTRACT_1D",
    )
    slit_curvature_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    slit_curvature_sof_data.write(
        files.sky.slit_curvature_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for extraction of the stellar spectrum
    # -------------------------------------------------------------------------
    stellar_extraction_sof_data = SofFile()
    stellar_extraction_sof_data.append(
        files.science.a_collapsed,
        "OBS_NODDING_OTHER",
    )
    stellar_extraction_sof_data.append(
        files.science.b_collapsed,
        "OBS_NODDING_OTHER",
    )
    stellar_extraction_sof_data.append(
        files.calibration.tracewave,
        "CAL_FLAT_TW",
    )
    stellar_extraction_sof_data.append(
        files.flat.normalized_master,
        "UTIL_MASTER_FLAT",
    )
    stellar_extraction_sof_data.append(
        files.calibration.dark_bpm,
        "CAL_DARK_BPM",
    )
    stellar_extraction_sof_data.write(
        files.stellar.sof,
    )

    # -------------------------------------------------------------------------
    # Write Molecfit preparation SOF for the sky spectrum
    # -------------------------------------------------------------------------
    molecfit_sky_sof_data = SofFile()
    molecfit_sky_sof_data.append(
        files.sky.extracted_1d,
        "UTIL_CALIB_EXTRACT_1D",
    )
    molecfit_sky_sof_data.append(
        files.flat.extracted_1d,
        "CAL_FLAT_EXTRACT_1D",
    )
    molecfit_sky_sof_data.write(
        files.molecfit.prepare_sky_sof,
    )

    # -------------------------------------------------------------------------
    # Write Molecfit preparation SOF for the stellar spectrum
    # -------------------------------------------------------------------------
    molecfit_star_sof_data = SofFile()
    molecfit_star_sof_data.append(
        files.stellar.extracted_1d,
        "UTIL_CALIB_EXTRACT_1D",
    )
    molecfit_star_sof_data.append(
        files.flat.extracted_1d,
        "CAL_FLAT_EXTRACT_1D",
    )
    molecfit_star_sof_data.write(
        files.molecfit.prepare_star_sof,
    )

    # -------------------------------------------------------------------------
    # Write SOF for applying the Molecfit wavelength calibration
    # -------------------------------------------------------------------------
    molecfit_apply_sof_data = SofFile()
    molecfit_apply_sof_data.append(
        files.stellar.extracted_1d,
        "UTIL_CALIB_EXTRACT_1D",
    )
    molecfit_apply_sof_data.append(
        files.molecfit.sky_result.best_model,
        "CAL_WAVE_MOLECFIT_MODEL_SKY",
    )
    molecfit_apply_sof_data.append(
        files.molecfit.sky_result.mapping,
        "CAL_WAVE_MOLECFIT_MAPPING_SKY",
    )
    molecfit_apply_sof_data.append(
        files.molecfit.star_result.best_model,
        "CAL_WAVE_MOLECFIT_MODEL_STAR",
    )
    molecfit_apply_sof_data.append(
        files.molecfit.star_result.mapping,
        "CAL_WAVE_MOLECFIT_MAPPING_STAR",
    )
    molecfit_apply_sof_data.write(
        files.molecfit.apply_sof,
    )

    # -------------------------------------------------------------------------
    # Prepare SOFs for reducing individual A and B frames
    # -------------------------------------------------------------------------
    # After the wavelength calibration, each observation is calibrated
    # individually. Corresponding A and B frames can subsequently be
    # subtracted pairwise.
    n_a = len(science_exps_A)
    n_b = len(science_exps_B)

    if n_a != n_b:
        raise ValueError(
            "Pairwise subtraction requires equal numbers of A and B "
            f"frames; found {n_a} A frames and {n_b} B frames."
        )

    a_frames = [
        IndividualFrameFiles.create(
            root=files.root,
            nod_position="A",
            index=index,
        )
        for index in range(n_a)
    ]

    b_frames = [
        IndividualFrameFiles.create(
            root=files.root,
            nod_position="B",
            index=index,
        )
        for index in range(n_b)
    ]

    # Write one SOF for each individual A observation.
    for exposure, frame in zip(
        science_exps_A,
        a_frames,
        strict=True,
    ):
        individual_sof_data = SofFile()
        individual_sof_data.append(
            Path(exposure),
            "OBS_NODDING_OTHER",
        )
        individual_sof_data.append(
            files.calibration.dark_bpm,
            "CAL_DARK_BPM",
        )
        individual_sof_data.append(
            files.calibration.master_semidark,
            "CAL_DARK_MASTER",
        )
        individual_sof_data.write(frame.sof)

    # Write one SOF for each individual B observation.
    for exposure, frame in zip(
        science_exps_B,
        b_frames,
        strict=True,
    ):
        individual_sof_data = SofFile()
        individual_sof_data.append(
            Path(exposure),
            "OBS_NODDING_OTHER",
        )
        individual_sof_data.append(
            files.calibration.dark_bpm,
            "CAL_DARK_BPM",
        )
        individual_sof_data.append(
            files.calibration.master_semidark,
            "CAL_DARK_MASTER",
        )
        individual_sof_data.write(frame.sof)
        
        
    shell_script = _write_shell(outdir, wl_setting, science_exps_A, science_exps_B, a_frames, b_frames, files)



# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _read(rawdir, wl_setting, target):

    # Get a list of just the calibration files
    fits_fns = glob.glob(join(rawdir, "CRIRE.*.fits"))
    fits_fns.sort()

    # Initialise columns for our calibration data frame
    cal_fns = []
    objects = []
    exp_times = []
    wl_settings = []
    ndits = []
    nod = []

    #cal_frames_kinds = ["FLAT", "DARK", "bet Pic", "bet Pic b"]
    cal_frames_kinds = ["FLAT", "DARK", target]

    # Populate our columns
    for fn in fits_fns:

        header = fits.getheader(fn)

        # Skip those without required keywords (e.g."EMISSION_LINES, PHOTO_FLUX)
        if "HIERARCH ESO INS WLEN ID" not in header or "OBJECT" not in header:
            continue
        # Skip anything other than the specific calibration frames we want
        elif header["OBJECT"] not in cal_frames_kinds:
            continue
        # And skip anything not in our current wavelength setting
        elif header["HIERARCH ESO INS WLEN ID"] != wl_setting:
            continue

        # Compile info
        cal_fns.append(fn)
        objects.append(header.get("OBJECT"))
        exp_times.append(header.get("HIERARCH ESO DET SEQ1 DIT"))
        wl_settings.append(header.get("HIERARCH ESO INS WLEN ID"))
        ndits.append(header.get("HIERARCH ESO DET NDIT"))
        nod.append(header.get("HIERARCH ESO SEQ NODPOS"))

    # Create dataframe
    # Build from a dict so that exp/ndit stay numeric (np.array([...]) would
    # turn every column into strings and break numeric comparisons).
    cal_frames = pd.DataFrame(
        {
            "fn": cal_fns,
            "object": objects,
            "exp": pd.to_numeric(pd.Series(exp_times, dtype="object"), errors="coerce"),
            "wl_setting": wl_settings,
            "ndit": pd.to_numeric(pd.Series(ndits, dtype="object"), errors="coerce"),
            "nod": nod,
        },
        index=np.arange(len(cal_fns)),
    )

    # Sort this by fn
    cal_frames.sort_values(by="fn", inplace=True)
            
    return cal_frames



def _check(cal_frames, exposure_time, target=None):
    
    is_flat = cal_frames["object"] == "FLAT"
    is_dark = cal_frames["object"] == "DARK"
    if target is not None:
        is_science = cal_frames["object"] == target
    else:
        is_science = (cal_frames["object"] == "bet Pic") | (cal_frames["object"] == "bet Pic b")
    is_science_A = is_science & (cal_frames["nod"] == "A")
    is_science_B = is_science & (cal_frames["nod"] == "B")
    if exposure_time is not None:
        exp_match = np.isclose(cal_frames["exp"].astype(float), float(exposure_time))
        is_science_A &= exp_match
        is_science_B &= exp_match
    
    # We should have a complete set of calibration frames
    if np.sum(is_flat) == 0:
        raise FileNotFoundError("Missing flat fields.")
    elif np.sum(is_dark) == 0:
        raise FileNotFoundError("Missing dark frames.")
    elif np.sum(is_science_A) == 0:
        raise FileNotFoundError("Missing nodding position A frames")
    elif np.sum(is_science_B) == 0:
        raise FileNotFoundError("Missing nodding position B frames")
    elif np.sum(is_science_A) % 2 != 0:
        raise ValueError("Requiring an even number of A positions (run RawDataset.fix())")
    elif np.sum(is_science_B) % 2 != 0:
        raise ValueError("Requiring an even number of B positions (run RawDataset.fix())")
    
    science_exps_A = cal_frames[is_science_A]["fn"]
    science_exps_B = cal_frames[is_science_B]["fn"]
    
    # There should only be a single exposure time and NDIT for flats and wave cals
    flat_exps = set(cal_frames[is_flat]["exp"])
    flat_ndits = set(cal_frames[is_flat]["ndit"])
    if len(flat_ndits) > 1:
        raise Exception("There should only be one flat NDIT settting")
    
    # If we have multiples exposures for the flats, raise a warning, plot a
    # diagnostic, and continue with the higher exposure. The user can then quickly
    # check the plot for saturation and hopefully keep things the same.
    if len(flat_exps) > 1 or len(flat_ndits) > 1:
        print("Warning, multiple sets of flats with exps: {}".format(flat_exps))
        print("Have adopted higher exp. Check flat_comparison.pdf for saturation.")
    
        # Grab the larger exposure
        flat_exp = list(flat_exps)[np.argmax(np.array(list(flat_exps)).astype(float))]
    else:
        flat_exp = list(flat_exps)[0]
    
    flat_ndit = list(flat_ndits)[0]
    
    # Raise an exception if we don't have a dark associated with each set of cals
    if not np.any(np.isin(cal_frames[is_dark]["exp"], flat_exp)):
        raise Exception("No darks for flats with exp={} sec".format(flat_exp))
    
    # Check that we have darks with exposure times and NDIT matching our flats, and
    # if so prepare the filenames for the associated master darks
    matches_flat_settings_mask = np.logical_and(
        cal_frames[is_dark]["exp"] == flat_exp,
        cal_frames[is_dark]["ndit"] == flat_ndit,
    )
    
    if np.sum(matches_flat_settings_mask) == 0:
        # Same policy as the validator/fix(): see adapters/crires_lm/policy.py
        from sothis.adapters.crires_lm.policy import STRICT_DARK_NDIT
        if STRICT_DARK_NDIT:
            raise Exception("No darks matching flat exposure and NDIT.")
        print(
            "Warning: no darks match the flat NDIT "
            f"(flat DIT={flat_exp}, NDIT={flat_ndit}); "
            "using darks with the same DIT only."
        )

    # Keep only darks with the flat DIT, so cr2res_cal_dark makes a single
    # master dark (cr2res_cal_dark_master.fits) for the flats.
    is_dark = is_dark & np.isclose(cal_frames["exp"].astype(float), float(flat_exp))

    return science_exps_A, science_exps_B, is_dark, is_flat

    
from shlex import quote
from typing import Sequence


def _write_shell(
    outdir: str | Path,
    wl_setting: str,
    science_exps_A: Sequence[str | Path],
    science_exps_B: Sequence[str | Path],
    a_frames: Sequence[IndividualFrameFiles],
    b_frames: Sequence[IndividualFrameFiles],
    files: ReductionFiles,
) -> Path:
    """
    Write a restartable shell script for the CRIRES+ reduction.

    Each logical reduction stage creates a completion marker in
    ``outdir/.reduction_state``. On subsequent runs, completed stages are
    skipped if their marker and all expected outputs still exist.

    Set ``FORCE=1`` when running the generated script to rerun every stage:

        FORCE=1 ./reduce_cals.sh

    Parameters
    ----------
    outdir
        Directory in which to write ``reduce_cals.sh``.
    wl_setting
        CRIRES+ wavelength setting, for example ``"K2148"``.
    science_exps_A
        Raw science exposures at nod position A.
    science_exps_B
        Raw science exposures at nod position B.
    a_frames
        File definitions for individually reduced A frames.
    b_frames
        File definitions for individually reduced B frames.
    files
        Hierarchical collection of reduction-file paths.

    Returns
    -------
    pathlib.Path
        Path to the generated executable shell script.
    """
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    python_cmd_dir = (
        Path(__file__).resolve().parent.parent / "tools"
    )

    # Pipeline command-line interfaces.
    esorex = "esorex"
    python = "python"
    # The CRIRES_LM Python recipes run through SOTHIS's pure-Python runner
    # (no pycpl / CPL >= 7.4 needed); SOTHIS_USE_PYESOREX=1 uses ESO's pyesorex.
    if os.environ.get("SOTHIS_USE_PYESOREX", "").lower() in ("1", "true", "yes"):
        pyesorex = "pyesorex"
    else:
        pyesorex = f"{python} -m sothis.adapters.crires_lm.pyrecipe"

    # Utility scripts distributed with the package.
    semidark_script = python_cmd_dir / "semidark.py"
    show_trace_script = python_cmd_dir / "cr2res_show_trace.py"
    show_spectrum_script = python_cmd_dir / "cr2res_show_spectrum.py"
    show_trace_curv_script = (
        python_cmd_dir / "cr2res_show_trace_curv.py"
    )
    trace_remove_script = (
        python_cmd_dir / "cr2res_util_trace_remove.py"
    )
    header_update_script = (
        python_cmd_dir / "cr2res_util_fits_header_update.py"
    )
    copy_keywords_script = (
        python_cmd_dir / "cr2res_util_copy_keywords.py"
    )
    check_molecfit_script = python_cmd_dir / "cr2res_check_molecfit.py"
    show_molecfit_script = (
        python_cmd_dir / "cr2res_show_molecfit.py"
    )
    pairwise_script = python_cmd_dir / "pairwise_sub.py"

    # SOTHIS-patched telluriccorr for the native macOS molecfit (built with
    # molecfit_patched/build_macos.sh); used by MOLECFIT_BACKEND=native-patched.
    molecfit_patched_lib = (
        Path(__file__).resolve().parent.parent.parent / "molecfit_patched" / "lib"
    )

    def q(value: str | Path) -> str:
        """Quote a value for safe use in the generated shell script."""
        return quote(str(value))

    def recipe_output_for(exposure: str | Path) -> Path:
        """
        Infer the initial output filename produced by cr2res_util_calib.

        This preserves the naming convention used by the original pipeline:
        ``raw`` is replaced by ``extr`` and ``_calibrated`` is inserted
        before the FITS suffix.
        """
        # esorex writes products into the working directory (outdir),
        # wherever the raw file lives.
        exposure_path = outdir / Path(exposure).name

        return exposure_path.with_name(
            f"{exposure_path.stem}_calibrated"
            f"{exposure_path.suffix}"
        )

    def restartable_stage(
        marker: str,
        description: str,
        stage_commands: Sequence[str],
        outputs: Sequence[str | Path] = (),
    ) -> list:
        """
        Wrap commands in a restartable shell stage.

        A stage is skipped only if:

        1. FORCE is not set to 1;
        2. its completion marker exists;
        3. every expected output exists and is non-empty.
        """
        marker = marker.removesuffix(".done")

        output_arguments = "".join(
            f" {q(output)}"
            for output in outputs
        )

        wrapped = [
            "\n",
            "# " + "-" * 75 + "\n",
            f"# {description}\n",
            "# " + "-" * 75 + "\n",
            (
                f"if stage_is_complete {q(marker)}"
                f"{output_arguments}; then\n"
            ),
            (
                "    echo "
                f"{q(f'Skipping completed stage: {description}')}\n"
            ),
            "else\n",
            f"    start_stage {q(marker)} {q(description)}\n",
        ]

        for command in stage_commands:
            command = command.rstrip("\n")

            for line in command.splitlines():
                wrapped.append(f"    {line}\n")

        wrapped.extend(
            [
                f"    finish_stage {q(marker)} {q(description)}\n",
                "fi\n",
            ]
        )

        return wrapped

    # -------------------------------------------------------------------------
    # Validate inputs before generating the shell script
    # -------------------------------------------------------------------------
    if len(science_exps_A) != len(a_frames):
        raise ValueError(
            "The number of A exposures does not match the number of "
            f"A frame definitions: {len(science_exps_A)} exposures "
            f"and {len(a_frames)} frame definitions."
        )

    if len(science_exps_B) != len(b_frames):
        raise ValueError(
            "The number of B exposures does not match the number of "
            f"B frame definitions: {len(science_exps_B)} exposures "
            f"and {len(b_frames)} frame definitions."
        )

    if len(a_frames) != len(b_frames):
        raise ValueError(
            "Pairwise subtraction requires equal numbers of A and B "
            f"frames; found {len(a_frames)} A frames and "
            f"{len(b_frames)} B frames."
        )

    state_dir = outdir / ".reduction_state"

    commands: list[str] = [
        "#!/usr/bin/env bash\n",
        "set -Eeuo pipefail\n",
        "\n",
        "# Generated restartable CRIRES+ reduction workflow.\n",
        f"# Wavelength setting: {wl_setting.upper()}\n",
        "\n",
        f"STATE_DIR={q(state_dir)}\n",
        'mkdir -p "$STATE_DIR"\n',
        "\n",
        "# Set FORCE=1 to rerun all completed stages.\n",
        'FORCE="${FORCE:-0}"\n',
        'CURRENT_STAGE="initialization"\n',
        "\n",
        "stage_is_complete() {\n",
        '    local marker="$1"\n',
        "    shift\n",
        "\n",
        '    if [[ "$FORCE" == "1" ]]; then\n',
        "        return 1\n",
        "    fi\n",
        "\n",
        '    if [[ ! -f "$STATE_DIR/$marker.done" ]]; then\n',
        "        return 1\n",
        "    fi\n",
        "\n",
        "    local output\n",
        '    for output in "$@"; do\n',
        '        if [[ ! -s "$output" ]]; then\n',
        (
            '            echo "Stage marker exists, but expected '
            'output is missing or empty: $output"\n'
        ),
        "            return 1\n",
        "        fi\n",
        "    done\n",
        "\n",
        "    return 0\n",
        "}\n",
        "\n",
        "start_stage() {\n",
        '    local marker="$1"\n',
        '    local description="$2"\n',
        "\n",
        '    CURRENT_STAGE="$description"\n',
        '    rm -f "$STATE_DIR/$marker.done"\n',
        '    echo "Running stage: $description"\n',
        "}\n",
        "\n",
        "finish_stage() {\n",
        '    local marker="$1"\n',
        '    local description="$2"\n',
        "\n",
        '    touch "$STATE_DIR/$marker.done"\n',
        '    echo "Completed stage: $description"\n',
        '    CURRENT_STAGE="idle"\n',
        "}\n",
        "\n",
        "reduction_error() {\n",
        '    local exit_code="$?"\n',
        '    local line_number="$1"\n',
        (
            '    echo "ERROR: reduction failed during stage: '
            '$CURRENT_STAGE" >&2\n'
        ),
        '    echo "ERROR: line $line_number, exit code $exit_code" >&2\n',
        '    exit "$exit_code"\n',
        "}\n",
        "\n",
        "trap 'reduction_error $LINENO' ERR\n",
        '\n# ---------------------------------------------------------------------------\n',
        f'MOLECFIT_PATCHED_LIB_DEFAULT={q(molecfit_patched_lib)}\n',
        '# Molecfit runtime wrapper\n',
        '# ---------------------------------------------------------------------------\n#',
        ' On macOS Apple Silicon, run molecfit_model in a clean Homebrew-only\n',
        '# environment. This avoids mixing Homebrew esorex/CPL/molecfit with MacPorts\n',
        '# binaries during FIT_WLC=1 wavelength fitting. Other esorex stages still use\n',
        '# the user\'s normal environment.\n',
        '''run_molecfit_model() {
            local rc_file="$1"
            local sof_file="$2"
            local backend="${MOLECFIT_BACKEND:-auto}"
        
            if [ "$backend" = "native" ]; then
                echo "Running molecfit_model with native backend"
                esorex --recipe-config="$rc_file" molecfit_model "$sof_file"
                return
            fi
        
            if [ "$backend" = "homebrew-clean" ]; then
                echo "Running molecfit_model with clean Homebrew runtime"
                env -i HOME="$HOME" USER="${USER:-}" TMPDIR="${TMPDIR:-/tmp}" PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" OMP_NUM_THREADS="1" OPENBLAS_NUM_THREADS="1" MKL_NUM_THREADS="1" /opt/homebrew/bin/esorex --recipe-config="$rc_file" molecfit_model "$sof_file"
                return
            fi
        
            if [ "$backend" = "container" ]; then
                run_molecfit_model_container "$rc_file" "$sof_file"
                return
            fi

            if [ "$backend" = "native-patched" ]; then
                run_molecfit_model_native_patched "$rc_file" "$sof_file"
                return
            fi
        
            if [ "$backend" = "auto" ]; then
                if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] && [ -f "${MOLECFIT_PATCHED_LIB:-$MOLECFIT_PATCHED_LIB_DEFAULT}/libtelluriccorr.1.dylib" ]; then
                    echo "macOS ARM detected: using native-patched backend for molecfit_model"
                    run_molecfit_model_native_patched "$rc_file" "$sof_file"
                elif [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
                    echo "macOS ARM detected (no patched native telluriccorr): using container backend for molecfit_model"
                    run_molecfit_model_container "$rc_file" "$sof_file"
                else
                    echo "Using native backend for molecfit_model"
                    esorex --recipe-config="$rc_file" molecfit_model "$sof_file"
                fi
                return
            fi
        
            echo "ERROR: Unknown MOLECFIT_BACKEND=$backend" >&2
            return 2
        }
''',
        '''run_molecfit_model_native_patched() {
            local rc_file="$1"
            local sof_file="$2"
            local lib="${MOLECFIT_PATCHED_LIB:-$MOLECFIT_PATCHED_LIB_DEFAULT}"
            local tc="${TELLURICCORRDIR:-$(brew --prefix telluriccorr 2>/dev/null || echo /opt/homebrew/opt/telluriccorr)}"
            if [ ! -f "$lib/libtelluriccorr.1.dylib" ]; then
                echo "ERROR: patched telluriccorr not found in $lib (run molecfit_patched/build_macos.sh)" >&2
                return 127
            fi
            echo "Running molecfit_model natively with patched telluriccorr ($lib, MF_WLC_MAX=${MF_WLC_MAX:-unset})"
            # esorex is called directly (not through a SIP-protected binary after
            # env), so DYLD_LIBRARY_PATH reaches it. The compiled-in data paths of
            # the patched build point to its build prefix: set them explicitly.
            env -i HOME="$HOME" USER="${USER:-}" TMPDIR="${TMPDIR:-/tmp}" \\
                PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" \\
                OMP_NUM_THREADS="1" OPENBLAS_NUM_THREADS="1" MKL_NUM_THREADS="1" \\
                DYLD_LIBRARY_PATH="$lib" \\
                TELLURICCORRDIR="$tc" TELLURICCORRDIR_DATA="${TELLURICCORRDIR_DATA:-$tc/share/molecfit/data}" \\
                ${MF_WLC_MAX:+MF_WLC_MAX="$MF_WLC_MAX"} \\
                /opt/homebrew/bin/esorex --recipe-config="$rc_file" molecfit_model "$sof_file"
        }
''',
        '''run_molecfit_model_container() {
            local rc_file="$1"
            local sof_file="$2"
            local engine="${CONTAINER_ENGINE:-$(command -v podman || command -v docker)}"
            local image="${MOLECFIT_IMAGE:-sothis-crires-lm-molecfit:patched}"

            if [ -z "$engine" ]; then
                echo "ERROR: MOLECFIT_BACKEND=container requested, but neither podman nor docker is available." >&2
                echo "See src/sothis/adapters/crires_lm/container/Containerfile for the setup." >&2
                return 127
            fi

            (
                # The extr/ folder is mounted as /work. Rewrite host paths
                # (e.g. TMP_PATH) in a container copy of the rc file.
                cd "$(dirname "$rc_file")" || exit 1
                local host_dir
                host_dir="$(pwd)"
                local rc_name
                rc_name="$(basename "$rc_file" .rc).container.rc"
                sed "s#${host_dir}#/work#g" "$(basename "$rc_file")" > "$rc_name"
                echo "Running molecfit_model in container ($engine, $image, MF_WLC_MAX=${MF_WLC_MAX:-unset})"
                # MF_WLC_MAX (optional) bounds the molecfit wavelength-correction
                # coefficients in the patched telluriccorr (see container/).
                local env_args=()
                if [ -n "${MF_WLC_MAX:-}" ]; then env_args=(-e "MF_WLC_MAX=${MF_WLC_MAX}"); fi
                "$engine" run --rm --platform linux/amd64 ${env_args[@]+"${env_args[@]}"} -v "${host_dir}:/work" -w /work "$image" esorex --recipe-config="$rc_name" molecfit_model "$(basename "$sof_file")"
            )
        }
''',
    ]

    # -------------------------------------------------------------------------
    # Stage 01: initial calibration
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="01_initial_calibration",
            description="Create master dark and initial trace wave",
            stage_commands=[
                (
                    f"{esorex} cr2res_cal_dark "
                    f"--bpm_method=LOCAL "
                    f"{q(files.calibration.dark_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_calib "
                    f"--collapse=MEDIAN "
                    f"{q(files.calibration.flat_sof)}"
                ),
                (
                    f"mv {q(files.calibration.calibrated_collapsed)} "
                    f"{q(files.calibration.flat_collapsed)}"
                ),
                (
                    f"{esorex} cr2res_util_trace "
                    f"{q(files.calibration.tracewave_sof)}"
                ),
            ],
            outputs=[
                files.calibration.master_dark,
                files.calibration.flat_collapsed,
                files.calibration.tracewave,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 02: initial BPM
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="02_initial_bpm",
            description="Create and refine the bad-pixel map",
            stage_commands=[
                (
                    f"{pyesorex} cr2res_util_bpm_create "
                    f"--bpm_method=NOLIGHTROWS "
                    f"{q(files.bpm.dark_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_bpm_merge "
                    f"{q(files.bpm.merge_sof)}"
                ),
                (
                    f"mv {q(files.bpm.merged)} "
                    f"{q(files.calibration.dark_bpm)}"
                ),
                (
                    f"{pyesorex} cr2res_util_bpm_create "
                    f"{q(files.bpm.dark_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_bpm_merge "
                    f"{q(files.bpm.merge_sof)}"
                ),
                (
                    f"mv {q(files.bpm.merged)} "
                    f"{q(files.calibration.dark_bpm)}"
                ),
                (
                    f"{pyesorex} cr2res_util_bpm_create "
                    f"{q(files.bpm.flat_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_bpm_merge "
                    f"{q(files.bpm.merge_sof)}"
                ),
                (
                    f"mv {q(files.bpm.merged)} "
                    f"{q(files.calibration.dark_bpm)}"
                ),
                (
                    f"{pyesorex} cr2res_util_bpm_create "
                    f"--bpm_method=ORDER "
                    f"--bpm_kappa=5 "
                    f"{q(files.bpm.dark_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_bpm_merge "
                    f"{q(files.bpm.merge_sof)}"
                ),
                (
                    f"mv {q(files.bpm.merged)} "
                    f"{q(files.calibration.dark_bpm)}"
                ),
            ],
            outputs=[files.calibration.dark_bpm],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 03: semi-dark and calibration diagnostics
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="03_semidark_diagnostics",
            description="Create semi-dark and calibration diagnostics",
            stage_commands=[
                (
                    f"{python} {q(semidark_script)} "
                    f"{q(files.calibration.master_dark)} "
                    f"{q(files.calibration.master_semidark)}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.calibration.flat_collapsed)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_trace.png')}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.calibration.master_dark)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_cal_dark.png')}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.calibration.dark_bpm)} "
                    f"--vmin=0 --vmax=1 "
                    f"--out={q(outdir / 'cr2res_cal_dark_bpm.png')}"
                ),
            ],
            outputs=[
                files.calibration.master_semidark,
                outdir / "cr2res_util_trace.png",
                outdir / "cr2res_cal_dark.png",
                outdir / "cr2res_cal_dark_bpm.png",
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 04: initial A/B and sky combination
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="04_initial_ab_sky",
            description="Combine A/B observations without slit curvature",
            stage_commands=[
                (
                    f"{esorex} cr2res_util_calib "
                    f"--collapse=MEDIAN "
                    f"--subtract_interorder_column=FALSE "
                    f"{q(files.science.a_sof)}"
                ),
                (
                    f"mv {q(files.calibration.calibrated_collapsed)} "
                    f"{q(files.science.a_collapsed)}"
                ),
                (
                    f"{python} {q(header_update_script)} "
                    f"{q(files.science.a_collapsed)} "
                    f"{q('HIERARCH ESO SEQ NODPOS')} A"
                ),
                (
                    f"{python} {q(copy_keywords_script)} "
                    f"{q(files.science.a_collapsed)} "
                    f"{q(list(science_exps_A)[0])} EXPTIME"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.science.a_collapsed)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine_A.png')}"
                ),
                (
                    f"{esorex} cr2res_util_calib "
                    f"--collapse=MEDIAN "
                    f"--subtract_interorder_column=FALSE "
                    f"{q(files.science.b_sof)}"
                ),
                (
                    f"mv {q(files.calibration.calibrated_collapsed)} "
                    f"{q(files.science.b_collapsed)}"
                ),
                (
                    f"{python} {q(header_update_script)} "
                    f"{q(files.science.b_collapsed)} "
                    f"{q('HIERARCH ESO SEQ NODPOS')} B"
                ),
                (
                    f"{python} {q(copy_keywords_script)} "
                    f"{q(files.science.b_collapsed)} "
                    f"{q(list(science_exps_B)[0])} EXPTIME"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.science.b_collapsed)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine_B.png')}"
                ),
                (
                    f"{pyesorex} cr2res_util_combine_sky "
                    f"{q(files.sky.combine_sof)}"
                ),
            ],
            outputs=[
                files.science.a_collapsed,
                files.science.b_collapsed,
                files.sky.combined,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 05: sky BPM refinement
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="05_sky_bpm",
            description="Refine bad-pixel map using combined sky",
            stage_commands=[
                (
                    f"{pyesorex} cr2res_util_bpm_create "
                    f"{q(files.bpm.sky_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_bpm_merge "
                    f"{q(files.bpm.merge_sof)}"
                ),
                (
                    f"mv {q(files.bpm.merged)} "
                    f"{q(files.calibration.dark_bpm)}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.sky.combined)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine.png')}"
                ),
            ],
            outputs=[
                files.calibration.dark_bpm,
                outdir / "cr2res_util_combine.png",
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 06: initial sky extraction
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="06_initial_sky_extraction",
            description="Extract sky spectrum without slit curvature",
            stage_commands=[
                (
                    f"{esorex} cr2res_util_extract "
                    f"--smooth_spec=0.0001 "
                    f"--swath_width=2048 "
                    f"{q(files.sky.extraction_sof)}"
                ),
                (
                    f"{python} {q(show_spectrum_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.sky.extracted_1d)} "
                    f"--out="
                    f"{q(outdir / 'cr2res_util_combine_sky_extr1D.png')}"
                ),
            ],
            outputs=[
                files.sky.extracted_1d,
                files.sky.extraction_model,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 07: optional order removal
    # -------------------------------------------------------------------------
    orders_to_remove = {
        "M4318": 5,
        "M4368": 5,
        "M4187": 7,
        "M4504": 6,
        "M4266": 2,
    }

    setting = wl_setting.upper()
    order_to_remove = orders_to_remove.get(setting)

    if order_to_remove is not None:
        commands.extend(
            restartable_stage(
                marker="07_remove_unreliable_order",
                description=(
                    f"Remove unreliable order {order_to_remove} "
                    f"for {setting}"
                ),
                stage_commands=[
                    (
                        f"{python} {q(trace_remove_script)} "
                        f"{q(files.calibration.tracewave)} "
                        f"{order_to_remove}"
                    ),
                ],
                outputs=[files.calibration.tracewave],
            )
        )

    # -------------------------------------------------------------------------
    # Stage 08: slit curvature
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="08_slit_curvature",
            description="Determine slit curvature from sky emission",
            stage_commands=[
                (
                    f"{pyesorex} cr2res_util_slit_curv_sky "
                    f"--degree_x=2 "
                    f"--degree_y=1 "
                    f"{q(files.sky.slit_curvature_sof)}"
                ),
                (
                    f"{python} {q(show_trace_curv_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.sky.combined)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_slit_curv.png')}"
                ),
            ],
            outputs=[
                files.calibration.tracewave,
                outdir / "cr2res_util_slit_curv.png",
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 09: normalized flat
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="09_normalized_flat",
            description="Extract and normalize the master flat",
            stage_commands=[
                (
                    f"{esorex} cr2res_util_extract "
                    f"--smooth_spec=0.0001 "
                    f"{q(files.flat.extraction_sof)}"
                ),
                (
                    f"{esorex} cr2res_util_normflat "
                    f"{q(files.flat.normalization_sof)}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.flat.normalized_master)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_normflat.png')}"
                ),
            ],
            outputs=[
                files.flat.extracted_1d,
                files.flat.slit_model,
                files.flat.normalized_master,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 10: final A/B and sky reduction
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="10_final_ab_sky",
            description=(
                "Repeat A/B and sky reduction with normalized flat"
            ),
            stage_commands=[
                (
                    f"{esorex} cr2res_util_calib "
                    f"--collapse=MEDIAN "
                    f"--subtract_interorder_column=FALSE "
                    f"{q(files.science.a_flat_sof)}"
                ),
                (
                    f"mv {q(files.calibration.calibrated_collapsed)} "
                    f"{q(files.science.a_collapsed)}"
                ),
                (
                    f"{python} {q(header_update_script)} "
                    f"{q(files.science.a_collapsed)} "
                    f"{q('HIERARCH ESO SEQ NODPOS')} A"
                ),
                (
                    f"{python} {q(copy_keywords_script)} "
                    f"{q(files.science.a_collapsed)} "
                    f"{q(list(science_exps_A)[0])} EXPTIME"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.science.a_collapsed)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine_A.png')}"
                ),
                (
                    f"{esorex} cr2res_util_calib "
                    f"--collapse=MEDIAN "
                    f"--subtract_interorder_column=FALSE "
                    f"{q(files.science.b_flat_sof)}"
                ),
                (
                    f"mv {q(files.calibration.calibrated_collapsed)} "
                    f"{q(files.science.b_collapsed)}"
                ),
                (
                    f"{python} {q(header_update_script)} "
                    f"{q(files.science.b_collapsed)} "
                    f"{q('HIERARCH ESO SEQ NODPOS')} B"
                ),
                (
                    f"{python} {q(copy_keywords_script)} "
                    f"{q(files.science.b_collapsed)} "
                    f"{q(list(science_exps_B)[0])} EXPTIME"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.science.b_collapsed)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine_B.png')}"
                ),
                (
                    f"{pyesorex} cr2res_util_combine_sky "
                    f"{q(files.sky.combine_sof)}"
                ),
                (
                    f"{python} {q(show_trace_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.sky.combined)} "
                    f"--bpm={q(files.calibration.dark_bpm)} "
                    f"--out={q(outdir / 'cr2res_util_combine.png')}"
                ),
            ],
            outputs=[
                files.science.a_collapsed,
                files.science.b_collapsed,
                files.sky.combined,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 11: final sky extraction
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="11_final_sky_extraction",
            description="Extract sky spectrum with slit curvature",
            stage_commands=[
                (
                    f"{esorex} cr2res_util_extract "
                    f"--smooth_spec=0.0001 "
                    f"--swath_width=2048 "
                    f"{q(files.sky.extraction_sof)}"
                ),
                (
                    f"{python} {q(show_spectrum_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.sky.extracted_1d)} "
                    f"--out="
                    f"{q(outdir / 'cr2res_util_combine_sky_extr1D.png')}"
                ),
            ],
            outputs=[
                files.sky.extracted_1d,
                files.sky.extraction_model,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 12: stellar extraction
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="12_stellar_extraction",
            description="Extract stellar spectrum",
            stage_commands=[
                (
                    f"{esorex} cr2res_obs_nodding "
                    f"--subtract_interorder_column=FALSE "
                    f"{q(files.stellar.sof)}"
                ),
                (
                    f"{python} {q(show_spectrum_script)} "
                    f"{q(files.calibration.tracewave)} "
                    f"{q(files.stellar.extracted_1d)} "
                    f"--out="
                    f"{q(outdir / 'cr2res_obs_nodding_extr1D.png')}"
                ),
            ],
            outputs=[files.stellar.extracted_1d],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 13: sky Molecfit
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="13_molecfit_sky",
            description="Fit Molecfit wavelength solution to sky",
            stage_commands=[
                (
                    f"{pyesorex} cr2res_wave_molecfit_prepare "
                    f"--transmission=False "
                    f"{q(files.molecfit.prepare_sky_sof)}"
                ),
                (
                    "run_molecfit_model "
                    f"{q(files.molecfit.model_config)} "
                    f"{q(files.molecfit.model_sof)}"
                ),
                (
                    f"mv {q(files.molecfit.generic_result.mapping)} "
                    f"{q(files.molecfit.sky_result.mapping)}"
                ),
                (
                    f"mv "
                    f"{q(files.molecfit.generic_result.best_model)} "
                    f"{q(files.molecfit.sky_result.best_model)}"
                ),
                (
                    f"{python} {q(check_molecfit_script)} "
                    f"{q(files.molecfit.sky_result.best_model)}"
                ),
            ],
            outputs=[
                files.molecfit.sky_result.mapping,
                files.molecfit.sky_result.best_model,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 14: stellar Molecfit
    # -------------------------------------------------------------------------
    commands.extend(
        restartable_stage(
            marker="14_molecfit_star",
            description=(
                "Fit Molecfit wavelength solution to stellar spectrum"
            ),
            stage_commands=[
                (
                    f"{pyesorex} cr2res_wave_molecfit_prepare "
                    f"--transmission=True "
                    f"{q(files.molecfit.prepare_star_sof)}"
                ),
                (
                    "run_molecfit_model "
                    f"{q(files.molecfit.model_config)} "
                    f"{q(files.molecfit.model_sof)}"
                ),
                (
                    f"mv {q(files.molecfit.generic_result.mapping)} "
                    f"{q(files.molecfit.star_result.mapping)}"
                ),
                (
                    f"mv "
                    f"{q(files.molecfit.generic_result.best_model)} "
                    f"{q(files.molecfit.star_result.best_model)}"
                ),
                (
                    f"{python} {q(check_molecfit_script)} "
                    f"{q(files.molecfit.star_result.best_model)}"
                ),
                (
                    f"{python} {q(show_molecfit_script)} "
                    f"-e={q(files.sky.extracted_1d)} "
                    f"--mfsk="
                    f"{q(files.molecfit.sky_result.best_model)} "
                    f"--mpsk="
                    f"{q(files.molecfit.sky_result.mapping)} "
                    f"--mfst="
                    f"{q(files.molecfit.star_result.best_model)} "
                    f"--mpst="
                    f"{q(files.molecfit.star_result.mapping)}"
                ),
            ],
            outputs=[
                files.molecfit.star_result.mapping,
                files.molecfit.star_result.best_model,
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Stage 15: apply Molecfit wavelength calibration
    # -------------------------------------------------------------------------
    # Add the concrete final output from cr2res_wave_molecfit_apply to the
    # outputs list once it is represented in ReductionFiles.
    commands.extend(
        restartable_stage(
            marker="15_molecfit_apply",
            description="Apply Molecfit wavelength calibration",
            stage_commands=[
                (
                    f"{pyesorex} cr2res_wave_molecfit_apply "
                    f"{q(files.molecfit.apply_sof)}"
                ),
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Individual A-frame stages
    # -------------------------------------------------------------------------
    for exposure, frame in zip(
        science_exps_A,
        a_frames,
        strict=True,
    ):
        recipe_output = recipe_output_for(exposure)
        marker = f"16_individual_A_{frame.index:04d}"

        commands.extend(
            restartable_stage(
                marker=marker,
                description=(
                    f"Reduce individual A frame {frame.index:04d}"
                ),
                stage_commands=[
                    (
                        f"{esorex} cr2res_util_calib "
                        f"--subtract_interorder_column=FALSE "
                        f"{q(frame.sof)}"
                    ),
                    (
                        f"mv {q(recipe_output)} "
                        f"{q(frame.calibrated)}"
                    ),
                    (
                        f"{python} {q(header_update_script)} "
                        f"{q(frame.calibrated)} "
                        f"{q('HIERARCH ESO SEQ NODPOS')} A"
                    ),
                ],
                outputs=[frame.calibrated],
            )
        )

    # -------------------------------------------------------------------------
    # Individual B-frame stages
    # -------------------------------------------------------------------------
    for exposure, frame in zip(
        science_exps_B,
        b_frames,
        strict=True,
    ):
        recipe_output = recipe_output_for(exposure)
        marker = f"17_individual_B_{frame.index:04d}"

        commands.extend(
            restartable_stage(
                marker=marker,
                description=(
                    f"Reduce individual B frame {frame.index:04d}"
                ),
                stage_commands=[
                    (
                        f"{esorex} cr2res_util_calib "
                        f"--subtract_interorder_column=FALSE "
                        f"{q(frame.sof)}"
                    ),
                    (
                        f"mv {q(recipe_output)} "
                        f"{q(frame.calibrated)}"
                    ),
                    (
                        f"{python} {q(header_update_script)} "
                        f"{q(frame.calibrated)} "
                        f"{q('HIERARCH ESO SEQ NODPOS')} B"
                    ),
                ],
                outputs=[frame.calibrated],
            )
        )

    # -------------------------------------------------------------------------
    # Pairwise subtraction stages
    # -------------------------------------------------------------------------
    for a_frame, b_frame in zip(
        a_frames,
        b_frames,
        strict=True,
    ):
        if a_frame.index != b_frame.index:
            raise ValueError(
                "Cannot pair frames with different indices: "
                f"A={a_frame.index}, B={b_frame.index}."
            )

        marker = f"18_pairwise_{a_frame.index:04d}"

        commands.extend(
            restartable_stage(
                marker=marker,
                description=(
                    f"Pairwise subtraction {a_frame.index:04d}"
                ),
                stage_commands=[
                    (
                        f"{python} {q(pairwise_script)} "
                        f"{q(a_frame.calibrated)} "
                        f"{q(b_frame.calibrated)} "
                        f"{q(a_frame.pair_subtracted)} "
                        f"{q(b_frame.pair_subtracted)}"
                    ),
                ],
                outputs=[
                    a_frame.pair_subtracted,
                    b_frame.pair_subtracted,
                ],
            )
        )

    commands.extend(
        [
            "\n",
            "# " + "-" * 75 + "\n",
            "# Reduction complete\n",
            "# " + "-" * 75 + "\n",
            'echo "CRIRES+ reduction completed successfully."\n',
        ]
    )

    # -------------------------------------------------------------------------
    # Write the shell script
    # -------------------------------------------------------------------------
    shell_script = outdir / "reduce_cals.sh"

    print(f"Creating data reduction script: {shell_script}")

    shell_script.write_text(
        "".join(commands),
        encoding="utf-8",
    )

    shell_script.chmod(
        shell_script.stat().st_mode | 0o111
    )

    return shell_script


# -----------------------------------------------------------------------------
# CLI entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    try:
        parser = argparse.ArgumentParser(prog="make_sof")
        parser.add_argument("setting", help="Wavelength setting of CRIRES+")
        parser.add_argument("-r", "--raw", help="Directory with raw data")
        parser.add_argument("-o", "--output", help="Output directory with processed data")
        parser.add_argument("-e", "--exposure-time", type=int, help="Filter by Exposure Time", default=None)
        parser.add_argument("-t", "--target", help="Science target name as in the OBJECT header keyword", default=None)
        args = parser.parse_args()
        wl_setting = args.setting.upper()
        rawdir = args.raw
        outdir = args.output
        exposure_time = args.exposure_time
        target = args.target
    except argparse.ArgumentError:
        raise ValueError("Not valid arguments")

    make_calibration_sofs(
        wl_setting,
        rawdir,
        outdir,
        target=target,
        exposure_time=exposure_time,
    )