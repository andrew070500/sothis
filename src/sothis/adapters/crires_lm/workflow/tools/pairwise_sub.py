# Written to be called from a shell script as:
# python pairwise_sub.py in_name out_name
# 1st arg: in_name_A - typically path plus A name
# 2nd arg: in_name_B - typically same path plus B name
# 3rd arg: out_name_AmB - typically same path plus A-B name
# 4th arg: out_name_BmA - typically same path plus B-A name
# Put me in "tools" folder, same path as e.g. cr2res_show_trace.py

from astropy.io import fits


def pairsub(in_name_A, in_name_B, out_name_AmB, out_name_BmA):

    hdulA = fits.open(in_name_A)
    hdulB = fits.open(in_name_B)

    data1A = hdulA[1].data
    data2A = hdulA[3].data
    data3A = hdulA[5].data
    
    data1B = hdulB[1].data
    data2B = hdulB[3].data
    data3B = hdulB[5].data

    data1AmB = data1A-data1B
    data2AmB = data2A-data2B
    data3AmB = data3A-data3B
    
    data1BmA = data1B-data1A
    data2BmA = data2B-data2A
    data3BmA = data3B-data3A

    hdulA[1].data = data1AmB
    hdulA[3].data = data2AmB
    hdulA[5].data = data3AmB
    
    hdulB[1].data = data1BmA
    hdulB[3].data = data2BmA
    hdulB[5].data = data3BmA

    hdulA.writeto(out_name_AmB, overwrite=True)
    hdulB.writeto(out_name_BmA, overwrite=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("infileA")
    parser.add_argument("infileB")
    parser.add_argument("outfileAmB")
    parser.add_argument("outfileBmA")
    args = parser.parse_args()

    in_name_A = args.infileA
    in_name_B = args.infileB
    out_name_AmB = args.outfileAmB
    out_name_BmA = args.outfileBmA

    pairsub(in_name_A, in_name_B, out_name_AmB, out_name_BmA)
