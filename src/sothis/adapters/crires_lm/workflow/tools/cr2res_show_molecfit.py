import matplotlib.pyplot as plt
from astropy.io import fits
import numpy as np
from tqdm import tqdm
import argparse
import sys

if __name__ == "__main__":
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser()
        parser.add_argument("-e", "--extracted")
        parser.add_argument("--mfsk", "--molecfit-sky")
        parser.add_argument("--mfst", "--molecfit-star")
        parser.add_argument("--mpsk", "--mapping-sky")
        parser.add_argument("--mpst", "--mapping-star")
        args = parser.parse_args()
        extracted_fname = args.extracted
        molecfit_fname_sky = args.mfsk
        molecfit_fname_star = args.mfst
        mapping_fname_sky = args.mpsk
        mapping_fname_star = args.mpst
    else:
        molecfit_fname_sky = "/scratch/ptah/anwe5599/CRIRES/2022-11-29/extr/BEST_FIT_MODEL_SKY.fits"
        molecfit_fname_star = "/scratch/ptah/anwe5599/CRIRES/2022-11-29/extr/BEST_FIT_MODEL_STAR.fits"
        extracted_fname = "/scratch/ptah/anwe5599/CRIRES/2022-11-29/extr/cr2res_util_combine_sky_extr1D.fits"
        mapping_fname_sky = "/scratch/ptah/anwe5599/CRIRES/2022-11-29/extr/MAPPING_SKY.fits"
        mapping_fname_star = "/scratch/ptah/anwe5599/CRIRES/2022-11-29/extr/MAPPING_STAR.fits"

    mf_hdu_star = fits.open(molecfit_fname_star)
    mf_hdu_sky = fits.open(molecfit_fname_sky)
    for label, hdu, fname in (("star", mf_hdu_star, molecfit_fname_star), ("sky", mf_hdu_sky, molecfit_fname_sky)):
        if len(hdu) < 2:
            sys.exit(f"molecfit produced no best-fit model for the {label} ({fname}); "
                     "see the molecfit_model errors above.")
    ex_hdu = fits.open(extracted_fname)
    map_hdu_star = fits.open(mapping_fname_star)
    mapping_star = map_hdu_star[1].data
    map_hdu_sky = fits.open(mapping_fname_sky)
    mapping_sky = map_hdu_sky[1].data


    chips = np.unique(mapping_sky["CHIP"])

    for chip in tqdm(chips):
        ext = f"CHIP{chip}.INT1"
        # ex_orders = np.sort([int(n[:2]) for n in ex_hdu[ext].data.names if n[-4:] == "SPEC"])
        orders = np.unique(mapping_sky[mapping_sky["CHIP"] == chip]["ORDER"])

        diffs = []
        diffs_std = []
        diffs_values = []
        diffs_x = []
        plotted = []

        for order in tqdm(orders):
            mf_idx_star = (mapping_star["CHIP"] == chip) & (mapping_star["ORDER"] == order)
            mf_idx_sky = (mapping_sky["CHIP"] == chip) & (mapping_sky["ORDER"] == order)
            if not mf_idx_star.any() or not mf_idx_sky.any():
                print(f"Chip {chip} order {order} was left out of a molecfit fit; not plotted.")
                continue
            mf_idx_star = mf_hdu_star[1].data["chip"] == mapping_star["MOLECFIT"][mf_idx_star][0]
            mf_data_star = mf_hdu_star[1].data[mf_idx_star]
            mf_spec_star = mf_data_star["mflux"]
            mf_wave_star = mf_data_star["mlambda"] * 1000

            mf_idx_sky = (mapping_sky["CHIP"] == chip) & (mapping_sky["ORDER"] == order)
            mf_idx_sky = mf_hdu_sky[1].data["chip"] == mapping_sky["MOLECFIT"][mf_idx_sky][0]
            mf_data_sky = mf_hdu_sky[1].data[mf_idx_sky]
            mf_spec_sky = mf_data_sky["mflux"]
            mf_wave_sky = mf_data_sky["mlambda"] * 1000

            ex_wave_star = mf_data_star["lambda"] * 1000
            ex_spec_star = mf_data_star["flux"]

            ex_wave_sky = mf_data_sky["lambda"] * 1000
            ex_spec_sky = mf_data_sky["flux"]

            mask_sky = mf_wave_sky != 0
            mask_star = mf_wave_star != 0

            # SANITY CHECK FOR MOLECFIT BAD FIT
            check_diffs = np.abs(np.diff(mf_wave_sky[mask_sky]))
            if(len(check_diffs) > 0):
                if(check_diffs[0] > 2):
                    tmp_indx = np.where(mask_sky)[0]
                    mf_wave_sky[tmp_indx[0]] = mf_wave_sky[mask_sky][1] - np.mean(check_diffs[1:-1])
                if(check_diffs[-1] > 2):
                    tmp_indx = np.where(mask_sky)[0]
                    mf_wave_sky[tmp_indx[-1]] = mf_wave_sky[mask_sky][-2] + np.mean(check_diffs[1:-1])

            if not np.any(mask_sky & mask_star):
                print(f"\n Skipping CHIP {chip} ORDER {order}: no overlap between sky and star data \n")
                plotted.append(order)
                diffs.append(np.nan)
                diffs_std.append(np.nan)
                continue

            mf_diff = np.abs(mf_wave_sky - mf_wave_star)
            max_diff = np.nanmax(mf_diff[mask_sky & mask_star])
            plotted += [order]
            diffs += [np.nanmean(mf_diff[mask_sky & mask_star])]
            diffs_std += [np.nanstd(mf_diff[mask_sky & mask_star])]
            diffs_values += [mf_diff[mask_sky & mask_star]]
            diffs_x += [np.linspace(order-0.5, order+0.5, mf_diff.size)[mask_sky & mask_star]]

            plt.clf()
            ax = plt.subplot(211)
            plt.title("STAR")
            plt.plot(mf_wave_star[mask_star], ex_spec_star[mask_star], label="Extracted")
            plt.plot(mf_wave_star[mask_star], mf_spec_star[mask_star], "--", label="Model")
            plt.subplot(212, sharex=ax)
            plt.title("SKY")
            plt.plot(mf_wave_sky[mask_sky], ex_spec_sky[mask_sky], label="Extracted")
            plt.plot(mf_wave_sky[mask_sky], mf_spec_sky[mask_sky], "--", label="Model")
            plt.legend()
            plt.suptitle(f"CHIP: {chip} ORDER: {order:02} DIFF: {max_diff:.2} nm")
            outname = f"cr2res_wave_molecfit_c{chip}_o{order:02}.png"
            tqdm.write(f"Saving plot: {outname}")
            plt.savefig(outname, dpi=600)

            pass

        plt.clf()
        plt.errorbar(plotted, diffs, diffs_std, fmt="+")
        for x, v in zip(diffs_x, diffs_values):
            plt.plot(x, v)
        plt.ylim(0, 0.1)
        plt.xlabel("Order")
        plt.ylabel(r"$\Delta\lambda$ [nm]")
        plt.title(f"Detector: {chip}")

        outname = f"cr2res_wave_molecfit_c{chip}.png"
        tqdm.write(f"Saving plot: {outname}")
        plt.savefig(outname)

