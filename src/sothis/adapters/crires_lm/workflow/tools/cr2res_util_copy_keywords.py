"""Copy header keywords (with their types) from a reference FITS file into
the primary header of a product.

cr2res_util_calib drops EXPTIME from its collapsed output, and
cr2res_obs_nodding then cannot compute the observation mid-time
("Property EXPTIME not found", barycorr from MJD-OBS = -1).

Usage: cr2res_util_copy_keywords.py <product.fits> <reference_raw.fits> KEY [KEY ...]
"""
import argparse

from astropy.io import fits

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    parser.add_argument("reference")
    parser.add_argument("keywords", nargs="+")
    args = parser.parse_args()

    ref = fits.getheader(args.reference)
    with fits.open(args.filename, mode="update") as hdu:
        for kw in args.keywords:
            if kw in ref:
                hdu[0].header[kw] = (ref[kw], ref.comments[kw])
            else:
                print(f"Warning: {kw} not in {args.reference}")
