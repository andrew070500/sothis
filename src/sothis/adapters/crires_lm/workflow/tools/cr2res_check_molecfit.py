"""Exit with an error if a molecfit BEST_FIT_MODEL file holds no fitted model.

molecfit_model can report "Recipe failed!" and still write its products and
exit 0; this check stops the reduction stage instead of marking it done.
"""
import sys

from astropy.io import fits

if __name__ == "__main__":
    for fname in sys.argv[1:]:
        with fits.open(fname) as hdu:
            if len(hdu) < 2 or hdu[1].data is None or len(hdu[1].data) == 0:
                sys.exit(f"molecfit produced no best-fit model in {fname}; see the molecfit_model errors above.")
