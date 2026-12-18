from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CalibrationFiles:
    dark_sof: Path
    flat_sof: Path
    tracewave_sof: Path

    calibrated_collapsed: Path
    flat_collapsed: Path
    tracewave: Path

    master_dark: Path
    master_semidark: Path
    dark_bpm: Path


@dataclass(frozen=True)
class CombinedScienceFiles:
    a_sof: Path
    b_sof: Path

    a_flat_sof: Path
    b_flat_sof: Path

    a_collapsed: Path
    b_collapsed: Path


@dataclass(frozen=True)
class SkyFiles:
    combine_sof: Path
    combined: Path

    extraction_sof: Path
    extracted_1d: Path
    extraction_model: Path

    slit_curvature_sof: Path


@dataclass(frozen=True)
class BPMFiles:
    dark_sof: Path
    flat_sof: Path
    sky_sof: Path
    extraction_sof: Path
    merge_sof: Path

    created: Path
    merged: Path


@dataclass(frozen=True)
class FlatFiles:
    extraction_sof: Path
    extracted_1d: Path
    slit_model: Path

    normalization_sof: Path
    normalized_master: Path


@dataclass(frozen=True)
class MolecfitResultFiles:
    best_model: Path
    mapping: Path


@dataclass(frozen=True)
class MolecfitFiles:
    prepare_sky_sof: Path
    prepare_star_sof: Path
    apply_sof: Path

    model_sof: Path
    model_config: Path

    generic_result: MolecfitResultFiles
    sky_result: MolecfitResultFiles
    star_result: MolecfitResultFiles


@dataclass(frozen=True)
class StellarExtractionFiles:
    sof: Path
    extracted_1d: Path
    
    
@dataclass(frozen=True)
class ReductionFiles:
    root: Path

    calibration: CalibrationFiles
    science: CombinedScienceFiles
    sky: SkyFiles
    bpm: BPMFiles
    flat: FlatFiles
    stellar: StellarExtractionFiles
    molecfit: MolecfitFiles

    @classmethod
    def from_output_directory(
        cls,
        outdir: str | Path,
    ) -> ReductionFiles:
        root = Path(outdir).expanduser().resolve()

        calibration = CalibrationFiles(
            dark_sof=root / "dark.sof",
            flat_sof=root / "flat.sof",
            tracewave_sof=root / "tracewave.sof",
            calibrated_collapsed=(
                root / "cr2res_util_calib_calibrated_collapsed.fits"
            ),
            flat_collapsed=(
                root / "cr2res_util_calib_flat_collapsed.fits"
            ),
            tracewave=(
                root / "cr2res_util_calib_flat_collapsed_tw.fits"
            ),
            master_dark=root / "cr2res_cal_dark_master.fits",
            #master_dark=root / "cr2res_cal_dark_{wl_setting}_5x3_master.fits",
            master_semidark=root / "cr2res_cal_semidark_master.fits",
            dark_bpm=root / "cr2res_cal_dark_bpm.fits",
            #dark_bpm=root / "cr2res_cal_dark_{wl_setting}_5x3_bpm.fits",
        )

        science = CombinedScienceFiles(
            a_sof=root / "combine_A.sof",
            b_sof=root / "combine_B.sof",
            a_flat_sof=root / "combine_A_flat.sof",
            b_flat_sof=root / "combine_B_flat.sof",
            a_collapsed=(
                root / "cr2res_util_calib_science_A_collapsed.fits"
            ),
            b_collapsed=(
                root / "cr2res_util_calib_science_B_collapsed.fits"
            ),
        )

        sky = SkyFiles(
            combine_sof=root / "sky.sof",
            combined=root / "cr2res_util_combine_sky.fits",
            extraction_sof=root / "sky_extr.sof",
            extracted_1d=(
                root / "cr2res_util_combine_sky_extr1D.fits"
            ),
            extraction_model=(
                root / "cr2res_util_combine_sky_extrModel.fits"
            ),
            slit_curvature_sof=root / "slit_curv.sof",
        )

        bpm = BPMFiles(
            dark_sof=root / "bpm_create.sof",
            flat_sof=root / "bpm_create2.sof",
            sky_sof=root / "bpm_create3.sof",
            extraction_sof=root / "bpm_create_extract.sof",
            merge_sof=root / "bpm_merge.sof",
            created=root / "cr2res_util_bpm_create.fits",
            merged=root / "cr2res_util_bpm_merge.fits",
        )

        flat = FlatFiles(
            extraction_sof=root / "flat_extr.sof",
            extracted_1d=(
                root
                / "cr2res_util_calib_flat_collapsed_extr1D.fits"
            ),
            slit_model=(
                root
                / "cr2res_util_calib_flat_collapsed_extrModel.fits"
            ),
            normalization_sof=root / "norm_flat.sof",
            normalized_master=(
                root / "cr2res_util_normflat_Open_master_flat.fits"
            ),
        )

        stellar = StellarExtractionFiles(
            sof=root / "extract_stellar.sof",
            extracted_1d=(
                root / "cr2res_obs_nodding_extracted_combined.fits"
            ),
        )

        molecfit = MolecfitFiles(
            prepare_sky_sof=root / "molecfit_sky.sof",
            prepare_star_sof=root / "molecfit_star.sof",
            apply_sof=root / "molecfit_apply.sof",
            model_sof=root / "molecfit_model.sof",
            model_config=root / "molecfit_model.rc",
            generic_result=MolecfitResultFiles(
                best_model=root / "BEST_FIT_MODEL.fits",
                mapping=root / "MAPPING.fits",
            ),
            sky_result=MolecfitResultFiles(
                best_model=root / "BEST_FIT_MODEL_SKY.fits",
                mapping=root / "MAPPING_SKY.fits",
            ),
            star_result=MolecfitResultFiles(
                best_model=root / "BEST_FIT_MODEL_STAR.fits",
                mapping=root / "MAPPING_STAR.fits",
            ),
        )

        return cls(
            root=root,
            calibration=calibration,
            science=science,
            sky=sky,
            bpm=bpm,
            flat=flat,
            stellar=stellar,
            molecfit=molecfit,
        )
    
    
    
@dataclass(frozen=True)
class IndividualFrameFiles:
    index: int
    nod_position: str

    sof: Path
    calibrated: Path
    pair_subtracted: Path

    @classmethod
    def create(
        cls,
        root: Path,
        nod_position: str,
        index: int,
    ) -> IndividualFrameFiles:
        nod = nod_position.upper()

        if nod not in {"A", "B"}:
            raise ValueError(
                f"Unsupported nod position: {nod_position!r}"
            )

        other_nod = "B" if nod == "A" else "A"

        return cls(
            index=index,
            nod_position=nod,
            sof=root / f"indiv_{nod}_{index:04d}.sof",
            calibrated=(
                root
                / f"cr2res_util_calib_science_{nod}"
                f"_indiv_{index}.fits"
            ),
            pair_subtracted=(
                root
                / f"cr2res_util_calib_science_{nod}m{other_nod}"
                f"_indiv_{index}.fits"
            ),
        )