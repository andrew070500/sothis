# Written to be called from a shell script as:
# python semidark.py in_name out_name
# 1st arg: in_name - typically path plus 'cr2res_cal_dark_master.fits'
# 2nd arg: out_name - typically same path plus 'cr2res_cal_semidark_master.fits'
# Put me in "tools" folder, same path as e.g. cr2res_show_trace.py

from astropy.io import fits


def halver(in_name, out_name):

    hdul = fits.open(in_name)

    data1 = hdul[1].data
    data2 = hdul[3].data
    data3 = hdul[5].data

    data1 = data1/2
    data2 = data2/2
    data3 = data3/2

    hdul[1].data = data1
    hdul[3].data = data2
    hdul[5].data = data3

    hdul.writeto(out_name, overwrite=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("infile")
    parser.add_argument("outfile")
    args = parser.parse_args()

    in_name = args.infile
    out_name = args.outfile

    halver(in_name, out_name)
