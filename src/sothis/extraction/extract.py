"""Spectral extraction and PSF modelling helpers for slit spectrographs.

Library used by ``PSF_subtraction_all_rows.py`` (imported as ``ex``):
box and optimal extraction along the slit, per-order pixel lists (slit
coordinate, flux, variance), and 1D/2D spline PSF models with sigma clipping.

Original author: Alexis Brandeker (2019).
"""
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import LSQUnivariateSpline, LSQBivariateSpline
from scipy.optimize import curve_fit
from lmfit.models import GaussianModel

def slit_extract(frame, variance, ord_mat, slitlen, uniform=False):
    """Extracts spectrum by simply adding up values of pixels aling slit.
    *** variance is the noise image of the same format as frame, specifying
    the variance of each pixel.
    *** ord_mat is a matrix defining the order positions for [order, colum]
    *** slitlen is the total slit length to integrate along (can be float)
    *** uniform  = True works best when slit is uniformly lit, and avoids
    problems of slit lengths sometimes changing by a single pixel due to round-off
    errors.
    RETURNS extracted spectrum as matrix with one order per row, and the
    number of columns as columns. Also returns variance of extracted
    spectrum.
    """
    slitrad = 0.5*slitlen
    nslitpix = slitrad*2
    nords = len(ord_mat)
    ncols = frame.shape[1]
    spec2D = np.zeros((nords, frame.shape[1]))
    var2D = np.zeros((nords, frame.shape[1]))

    for n in range(nords):
        print('Extracting order {}'.format(n))

        for col in range(ncols):
            if ord_mat[n, col] < 0 or ord_mat[n, col] >= frame.shape[0]:
                continue
            i0 = int(round(ord_mat[n, col] - slitrad))
            i1 = int(round(ord_mat[n, col] + slitrad))

            if i0 < 0:
                i0 = 0
            if i1 >= frame.shape[0]:
                i1 = frame.shape[0] - 1
            if uniform:
                spec2D[n, col] = np.mean(frame[i0:i1, col])*nslitpix
                var2D[n, col] = np.mean(variance[i0:i1, col])*nslitpix
            else:
                spec2D[n, col] = np.sum(frame[i0:i1, col])
                var2D[n, col] = np.sum(variance[i0:i1, col])
    return spec2D, var2D

# flux_coo and make_pix_list mask stellar emission features.

def flux_coo(frame, variance, ord_pos, slitlen, mask, offset):
    """  Produces array with coordinates and their flux and noise,
    to be used when producing PSFs.
    frame and variance are 2D arrays, ord_pos is array of pixel
    positions of order, slitlen is length of slit in pixels.
    *** ord_pos is a 1D-array describing the order position in the image
    as a function of column. Note that flux_coo works on a single order.
    RETURNS array with columns coordinate, flux, variance.
    Also returns array with columns column, index in pix_array.
    This is used to be able to pick data from desired columns. E.g., if
    the data in pix_array from columns 100 to 300 are desired, those correspond
    to indices col_array_pos[100,0] to col_array_pos[300,0] in the pix_array.
    """
    slitrad = slitlen*0.5
    ncols = frame.shape[1]

    col_array_pos = np.zeros((ncols, 4), dtype=int)  # position and length in array, and indices for windowed normalisation
    pix_list = []
    col_pos = 0

    for col in range(ncols):
        col_array_pos[col, 0] = col_pos

        if ord_pos[col] < 0 or ord_pos[col] >= frame.shape[0]:
            continue
        i0 = int(round(ord_pos[col] - slitrad))
        if mask[col] is False:
            i1 = int(round(ord_pos[col]))  # uptil 3 pix from stellar center to avoid taking planet data
        else:
            i1 = int(round(ord_pos[col] + slitrad))

        if i0 < 0:
            i0 = 0
        if i1 >= frame.shape[0]:
            i1 = frame.shape[0] - 1
        npix = i1-i0
        col_array = np.zeros((npix, 3))
        if mask[col] is False:
            continue
        pos_array = np.array(range(i0, i1)) - ord_pos[col]
        col_array[:, 0] = pos_array
        col_array[:, 1] = frame[i0:i1, col]
        col_array[:, 2] = variance[i0:i1, col]
        pix_list.append(col_array)
        col_array_pos[col, 1] = npix
        """Saving indices for a 10 pixel size windowed normalisation around the stellar center"""
        for i, n in enumerate(pos_array):
            if n > (offset - 3) and n < (offset - 2):
                index1 = i
            if n > (offset + 2) and n < (offset + 3):
                index2 = i
        col_array_pos[col, 2] = index1
        col_array_pos[col, 3] = index2
        col_pos += npix


    # Make continuous array out of list of arrays
    num_entries = np.sum([p.shape[0] for p in pix_list])
    pix_array = np.zeros((num_entries, 3))
    entry = 0
    for p in pix_list:
        N = len(p)
        pix_array[entry:(entry+N), :] = p
        entry += N
    return pix_array, col_array_pos

def make_pix_list(frame, variance, ord_mat, slitlen, mask_psf, offset_mat):
    """Applies flux_coo on multiple orders, and puts the results
    in lists.
    """
    nords = ord_mat.shape[0]
    pix_list, col_list = [], []
    for order in range(nords):
        pix_arr, col_arr = flux_coo(frame, variance, ord_mat[order], slitlen, mask_psf[order], offset_mat[order])
        pix_list.append(pix_arr)
        col_list.append(col_arr)
    return pix_list, col_list


# norm_flux_coo uses a windowed normalisation and sigma filtering to remove outliers.

def f(x, A, B):
    """Straight line A*x + B, used by :func:`sigma_filter`."""
    return A*x + B

def sigma_filter(pix_list, clip):
    """Iteratively clip outliers from a straight-line fit.

    pix_list: (N, >=2) array, column 0 = x, column 1 = y. Points deviating more
    than ``clip`` standard deviations from the fit are dropped, for at most 20
    iterations or until fewer than half as many points are removed as in the
    previous pass. Returns the kept rows.
    """
    temp_list = pix_list
    len_diff = 1
    for i in range(20):
        popt, pcov = curve_fit(f, temp_list[:, 0], temp_list[:, 1])
        pred_list = f(temp_list[:, 0], popt[0], popt[1])
        deviation = np.abs(pred_list-temp_list[:, 1])
        sig = np.std(temp_list[:, 1])
        mask = (deviation) < clip*sig
        new_diff = len(temp_list)-len(temp_list[mask])
        per_dev = new_diff/len_diff
        len_diff = new_diff
        temp_list = temp_list[mask]
        if per_dev < 0.5:
            break
    return temp_list

def norm_flux_coo(order, pix_array, col_array_pos, norm_coeff, spec=None):
    """
    Normalises the fluxes by summing up pixel values.
    If no normalisation spectrum is provided, the pixel
    sum is used.
    """
    norm_array = pix_array.copy()
    ncols = len(col_array_pos)
    min_norm = 1 # 0.01
    for col in range(ncols):
        ind0 = col_array_pos[col][0]
        ind1 = ind0 + col_array_pos[col][1]
        # 10-pixel normalisation window around the stellar centre
        ind2 = ind0 + col_array_pos[col][2]
        ind3 = ind0 + col_array_pos[col][3]
        if spec is None:
            nonzero_array = pix_array[ind2:ind3, 1]
            norm_sum = np.sum(nonzero_array[np.where(nonzero_array>0)])
        else:
            norm_sum = spec[col]
        norm_sum = np.maximum(norm_sum, min_norm)
        norm_array[ind0:ind1, 1] = pix_array[ind0:ind1, 1]/norm_sum
        norm_array[ind0:ind1, 2] = pix_array[ind0:ind1, 2]/norm_sum**2

    norm_data = norm_array
    norm_coeff[col] = norm_sum
    return np.array([norm_coeff, norm_data], dtype=object)


def norm_pix_list(pix_list, col_list, ord_mat, norm_factor, spec2D=None):
    """ Normalises the fluxes by summing up pixel values.
    If no normalisation spectrum is provided, the pixel
    sum is used.
    """
    norm_list = []
    nords = len(pix_list)
    for order in range(nords):
        if spec2D is None:
            spec1D = None
        else:
            spec1D = spec2D[order]
        norm_biglist = norm_flux_coo(order, pix_list[order], col_list[order], norm_factor[order], spec1D)
        norm_list.append(norm_biglist[1])
        if spec2D is None:
            norm_factor[order, :] = norm_biglist[0]
    return norm_factor, norm_list

###########################################################
def order_uniform_psf(frame, ord_mat, slitlen, edgeoff=0):
    """Produces pixel-sampled PSFs for each column, where
    the PSF is uniform over the slit.
    NOTE: The PSF should be normalised in full, not only the part
    inside slit. To avoid edge-effects of sampling a variable part
    of the PSF, the normalisation is averaged over the whole order
    length.
    """
    slitrad = slitlen*0.5 + edgeoff
    npix = np.round(slitrad*2)
    ncols = frame.shape[1]
    nords = ord_mat.shape[0]

    for order in range(nords):
        for col in range(ncols):
            if ord_mat[order, col] < 0 or ord_mat[order, col] >= frame.shape[0]:
                continue
            i0 = int(round(ord_mat[order, col] - slitrad))
            i1 = int(round(ord_mat[order, col] + slitrad))

            if i0 < 0:
                i0 = 0
            if i1 >= frame.shape[0]:
                i1 = frame.shape[0] - 1

            frame[i0:i1, col] = 1
            frame[i0:i1, col] /= npix  # Average number of pix in slit
    return frame


def order_single_psf(frame, ord_pos, slitlen, pix_array, med_filt=False, flag=True):
    """Derives one single PSF spline for the whole order, and
    then uses it to generate the pixel-sampled PSFs for each column.
    """
    slitrad = slitlen*0.5
    ncols = frame.shape[1]

    sort_arr = pix_array[pix_array[:, 0].argsort(), :]

    if med_filt == False:
        sort_new = sort_arr
    else:
        sort_new = []
        i = 0
        while i < len(sort_arr)-99:
            x = sort_arr[:, 0][i+50]
            y = np.median(sort_arr[:, 1][i:i+100])
            z = np.median(sort_arr[:, 2][i:i+100])
            sort_new.append([x, y, z])
            i += 100
        sort_new = np.vstack(sort_new)

    psf_spline, mask = spline_psf(sort_new, flag=flag, oversample=1) # default clip for red arm is 5, oversample is 1

    for col in range(ncols):
        if ord_pos[col] < 0 or ord_pos[col] >= frame.shape[0]:
            continue
        i0 = int(round(ord_pos[col] - slitrad))
        i1 = int(round(ord_pos[col] + slitrad))
        if i0 < 0:
            i0 = 0
        if i1 >= frame.shape[0]:
            i1 = frame.shape[0] - 1

        x = np.arange(i0, i1) - ord_pos[col]
        frame[i0:i1, col] = psf_spline(x)
        frame[i0:i1, col] /= np.sum(frame[i0:i1, col])  # Enforce normalisation
    return frame, psf_spline


def make_single_psf_frame(arm, shape, ord_mat, slitlen, pix_list, flag=True):
    """Fit one spline PSF per order and paint it into a frame.

    arm: instrument arm ('BLUE' uses no median filter for orders < 11).
    shape: shape of the output frame. ord_mat: order trace positions
    [order, column]. pix_list: per-order pixel arrays from :func:`make_pix_list`.
    Returns the PSF frame and the list of per-order spline fits.
    """
    nords = ord_mat.shape[0]
    psf_frame = np.zeros(shape)
    psf_fit_array = []

    for order in range(nords):
        print(f'Order {order}')
        new_list = pix_list[order][np.isnan(pix_list[order][:, 1])!=True]
        if arm=='BLUE' and order <11:
            psf_frame, spline = order_single_psf(psf_frame, ord_mat[order], slitlen, new_list, flag)
        else:
            psf_frame, spline = order_single_psf(psf_frame, ord_mat[order], slitlen, new_list, med_filt=True, flag=flag)
        psf_fit_array.append(spline)
    return psf_frame, psf_fit_array


def order_multi_psf(frame, ord_pos, slitlen, pix_array, col_array_pos, colrad=100):
    """Derives one PSF spline for each column, and
    uses it to generate the pixel-sampled PSF for each column.
    """
    slitrad = slitlen*0.5
    ncols = frame.shape[1]
    nretries = 4
    curr_rad = colrad
    spline = []

    for col in range(ncols):
        if ord_pos[col] < 0 or ord_pos[col] >= frame.shape[0]:
            continue
        i0 = int(round(ord_pos[col] - slitrad))
        i1 = int(round(ord_pos[col] + slitrad))
        if i0 < 0:
            i0 = 0
        if i1 >= frame.shape[0]:
            i1 = frame.shape[0] - 1

        for retry in range(nretries):
            try:
                col_start = int(round(col - curr_rad))
                col_end = int(round(col + curr_rad))
                if col_start < 0:
                    col_start = 0
                if col_end >= ncols:
                    col_end = -1

                sub_arr = pix_array[col_array_pos[col_start, 0]:col_array_pos[col_end, 0], :]
                sort_arr = sub_arr[sub_arr[:, 0].argsort(), :]
                psf_spline, mask = spline_psf(sort_arr, oversample=1)
                spline.append(psf_spline)
            except IndexError:
                curr_rad *= 2
                print('Retrying with colrad = {:d} columns'.format(curr_rad))
                continue
            break
        curr_rad = colrad
        x = np.arange(i0, i1) - ord_pos[col]
        frame[i0:i1, col] = np.maximum(psf_spline(x), 0)  # Enforce positivity
        frame[i0:i1, col] /= np.sum(frame[i0:i1, col])  # Enforce normalisation

    return frame, spline


def make_multi_psf_frame(shape, ord_mat, slitlen, pix_list, col_list, colrad=100):
    """Produces PSFssampled to the image.
    *** colrad is the window ofcolumns around each column0 to use for the
    PSF determination of that column0.
    """
    nords = ord_mat.shape[0]
    psf_frame = np.zeros(shape)
    psf_fit_array = []
    for order in range(nords):
        print('PSF for order {} / {}'.format(order+1, nords))
        psf_frame, spline = order_multi_psf(psf_frame, ord_mat[order], slitlen, pix_list[order],
                        col_list[order], colrad)
        psf_fit_array.append(spline)
    return psf_frame, psf_fit_array


def mp_multi_psf(params):
    """Helper function to compute PSFs in parallel using
    multple threads
    """
    psf_frame = params[0]
    ord_pos = params[1]
    slitlen = params[2]
    pix_arr = params[3]
    col_arr = params[4]
    colrad = params[5]
    print('Producing order PSF...')
    return order_multi_psf(psf_frame, ord_pos, slitlen, pix_arr,
                           col_arr, colrad)


def mp_make_multi_psf_frame(shape, ord_mat, slitlen, pix_list, col_list, colrad=100):
    """Produces PSFs using parallel computing where the PSFs for each order
    is computed in a separate thread. The returned frame is the derived
    PSF for each order, sampled in the image.
    *** colrad is the window ofcolumns around each column0 to use for the
    PSF determination of that column0.
    """
    nords = ord_mat.shape[0]
    psf_frame = np.zeros(shape)
    t0 = time.time()

    params = []
    for order in range(nords):
        params.append([psf_frame, ord_mat[order], slitlen, pix_list[order],
                       col_list[order], colrad])

    print('Starting with {:d} orders'.format(nords))
    with Pool(nords) as p:
        psfs = p.map(mp_multi_psf, params)

    for order in range(nords):
        psf_frame += psfs[order]
    print('[{:.1f} s] Finished with PSFs!'.format(time.time()-t0))

    return psf_frame


# Optimal extraction with global normalisation of the spectrum.
def psf_extract(psf_frame, data, variance, mask, ord_mat, slitlen, mask_psf, norm_factor, center_star=True, grnflag=True, plflag=False):
    """Use derived PSF frame (the psf sampled on the image) to extract the spectrum.
    RETURNS the extracted flux as a matrix on format [order, column]
    Also rerturns the variance of each flux point in the same format.'
    Also returns a synthetic image, using the flux and the PSF frame;
    useful for producing a residual image.
    If center_star, then only the central parts of the PSF are fitted. This
    reduces any circumstellar emission influencing the derived flux.
    For single PSF fits to the whole order, a global re-normalisation of the extracted 
    spectrum is carried out (when grnflag = True).
    """
    longslitrad = slitlen*0.5
    if center_star is True:
        if plflag is True:
            slitrad = 3
        else:
            slitrad = 5  # original value 2
    else:
        slitrad = longslitrad

    ncols = data.shape[1]
    nords = ord_mat.shape[0]

    spec = np.zeros((nords, ncols))
    var = np.zeros((nords, ncols))
    synth = np.zeros(data.shape)

    print('Extracting orders...')
    for order in range(nords):
        for col in range(ncols):
            if ord_mat[order, col] < 0 or ord_mat[order, col] >= data.shape[0]:
                continue
            i0 = int(round(ord_mat[order, col] - slitrad))
            i1 = int(round(ord_mat[order, col] + slitrad))

            if i0 < 0:
                i0 = 0
            if i1 >= data.shape[0]:
                i1 = data.shape[0] - 1

            j0 = int(round(ord_mat[order, col] - longslitrad))
            j1 = int(round(ord_mat[order, col] + longslitrad))

            if j0 < 0:
                j0 = 0
            if j1 >= data.shape[0]:
                j1 = data.shape[0] - 1

            ind = np.array(range(i0, i1))
            mask2 = psf_frame[ind, col] > 0
            ind = ind[mask2]
            denom = np.sum(mask[ind, col] * psf_frame[ind, col]**2 /
                           variance[ind, col])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec[order, col] = (np.sum(mask[ind, col] * psf_frame[ind, col] *
                                           data[ind, col] / variance[ind, col]) / denom)
                var[order, col] = np.sum(mask[ind, col] * psf_frame[ind, col]) / denom
            synth[j0:j1, col] = spec[order, col] * psf_frame[j0:j1, col]

    if grnflag is True:
        sp = np.ones_like(spec)  # global normalisation
        for order in range(nords):
            mask_ord = mask_psf[order]
            sp_ord = spec[order]
            sp_norm = sp_ord/np.sum(sp_ord[mask_ord])
            norm_in = np.sum(norm_factor[order])
            sp[order] = sp_norm * norm_in
        spec = sp

    return spec, var, synth


def positive_extract(psf_frame, data, variance, mask, ord_mat, slitlen):
    """Don't rmember exactly what this does, I think it only fits pixels
    that are positive to avoid undersubtracting absorption lines. TODO:
        check what this function does in detail.
    """
    slitrad = 2
    longslitrad = slitlen*0.5
    ncols = data.shape[1]
    nords = ord_mat.shape[0]

    spec = np.zeros((nords, ncols))
    synth = np.zeros(data.shape)

    print('Extracting orders...')
    for order in range(nords):
        for col in range(ncols):
            if ord_mat[order, col] < 0 or ord_mat[order, col] >= data.shape[0]:
                continue
            i0 = int(round(ord_mat[order, col] - slitrad))
            i1 = int(round(ord_mat[order, col] + slitrad))

            if i0 < 0:
                i0 = 0
            if i1 >= data.shape[0]:
                i1 = data.shape[0] - 1

            j0 = int(round(ord_mat[order, col] - longslitrad))
            j1 = int(round(ord_mat[order, col] + longslitrad))

            if j0 < 0:
                j0 = 0
            if j1 >= data.shape[0]:
                j1 = data.shape[0] - 1

            ind = np.array(range(i0, i1))
            mask2 = psf_frame[ind, col] > 0
            ind = ind[mask2]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                spec[order, col] = np.min(mask[ind, col] *
                                          data[ind, col] / psf_frame[ind, col])
            synth[j0:j1, col] = spec[order, col] * psf_frame[j0:j1, col]
    return spec, synth


def psf_synth(spec, psf_frame, ord_mat, slitlen):
    """Produces a synthetic frame from the flux and a PSF-frame
    """
    slitrad = slitlen*0.5
    ncols = psf_frame.shape[1]
    nords = ord_mat.shape[0]
    synth = np.zeros(psf_frame.shape)

    for order in range(nords):
        for col in range(ncols):
            if ord_mat[order, col] < 0 or ord_mat[order, col] >= psf_frame.shape[0]:
                continue
            i0 = int(round(ord_mat[order, col] - slitrad))
            i1 = int(round(ord_mat[order, col] + slitrad))

            if i0 < 0:
                i0 = 0
            if i1 >= psf_frame.shape[0]:
                i1 = psf_frame.shape[0] - 1
            synth[i0:i1, col] = spec[order, col] * psf_frame[i0:i1, col]
    return synth


def spline_smooth_mat(spec, variance, smo_len=20, clip=5, niter=3):
    """Smoothens a spectrum of multiple orders by using spline fits.
    The idea is to reduce the influence of narrow absorption lines
    (telluric or circumstellar), in case the star itself shows a pretty
    smooth spectrum (like beta Pic)
    Smoothens each order (2D spec)
    """
    ncols = spec.shape[1]
    nords = spec.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weights = np.ones(variance.shape)
    weights[variance == 0] = 0
    weights[np.isnan(variance)] = 0
    weights[np.isnan(spec)] = 0
    spec[np.isnan(spec)] = 0
    spec[np.isnan(variance)] = 0
    cols = np.arange(ncols)
    smooth = np.zeros(spec.shape)

    for order in range(nords):
        ord_start = (weights[order, :] > 0).argmax()
        ord_end = ncols - (np.flip(weights[order, :]) > 0).argmax()
        t = np.arange(ord_start+smo_len, ord_end-smo_len, smo_len)
        mask = (cols == cols)
        for n in range(niter):
            spline = LSQUnivariateSpline(x=cols[mask],
                                         y=spec[order, mask],
                                         t=t,
                                         w=weights[order, mask])
            std = np.std(spline(cols[mask])-spec[order, mask])
            mask = np.abs(spline(cols)-spec[order, :]) < clip*std
        smooth[order, ord_start:ord_end] = spline(cols[ord_start:ord_end])
    return smooth


def spline_smooth(spec, variance, smooth_len=20, clip=5, niter=3):
    """Smoothens a single order (1D spec)
    """
    t = np.arange(smooth_len, len(spec)-smooth_len, smooth_len)
    weights = spec/variance
    x = np.arange(len(spec))
    mask = (x == x)
    for n in range(niter):
        spline = LSQUnivariateSpline(x=x[mask],
                                     y=spec[mask],
                                     t=t,
                                     w=weights[mask])
        std = np.std(spline(x[mask])-spec[mask])
        mask = np.abs(spline(x)-spec) < clip*std
    return spline(x)


def norm_flat(flatfield, ord_sel, ord_mat, slitlen, smo_len=10):
    """Fits a blaze function to the flat field and produces
    a flat field with the blaze removed and the blaze itself
    """
    nords = ord_mat.shape[0]
    nrows = flatfield.shape[0]
    ncols = ord_mat.shape[1]
    sp = np.zeros(ord_mat.shape)
    ord_rad = 0.5*slitlen

    for order in range(nords):
        for col in range(ncols):
            row = ord_mat[order, col]
            i0 = int(row - ord_rad)
            i1 = int(row + ord_rad)
            if i0 > (nrows-1) or i1 < 0:
                continue
            if i0 < 0:
                i0 = 0
            if i1 >= nrows:
                i1 = nrows - 1
            sp[order, col] = np.median(flatfield[i0:i1, col])*slitlen
    var = np.ones(sp.shape)
    psf_frame = np.zeros(flatfield.shape)
    psf_uni = order_uniform_psf(psf_frame, ord_mat, slitlen)
    blaze = spline_smooth_mat(sp, var, smo_len=smo_len)
    blaze[blaze <= 1e-3] = 1e-3
    sysm = psf_synth(blaze, psf_uni, ord_mat, slitlen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        norm_flat = flatfield / sysm
    norm_flat[ord_sel < 1] = 1
    return norm_flat, blaze


def spline_psf(pix_sorted, flag=True, oversample=1, clip=5, num_iter=3):
    """Fits a spline PSF to a pixel array with three columns
    (pixel coordinate, flux, variance). Also returns
    a list with the clipped pixels as a boolean mask.
    """
    t0 = pix_sorted[0, 0] + 1/oversample
    t1 = pix_sorted[-1, 0] - 1/oversample
    t = np.linspace(t0, t1, int(t1-t0)*oversample)
    
    # Condition to ensure there is atleast 1 data point in between every knot
    mask_t = np.ones(t.shape, dtype=bool)
    for i1 in range(len(t)-1):
        for i2 in pix_sorted[:, 0]:
            if i2>t[i1] and i2<t[i1+1]:
                mask_t[i1] = False
                break

    t = t[mask_t==False]

    weights = np.maximum(1/pix_sorted[:, 2], 0)
    if flag is True:
        psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                         y=pix_sorted[:, 1],
                                         t=t,
                                         w=weights)
    else:
        psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                         y=pix_sorted[:, 1],
                                         t=t,
                                         w=None)

    limit = clip*pix_sorted[:, 2]**0.5   # "clip"-sigma limit

    for n in range(num_iter):
        deviation = np.abs(psf_spline(pix_sorted[:, 0]) - pix_sorted[:, 1])/limit
        ind = np.argsort(deviation)[::-1][:int(0.05*len(pix_sorted[:, 1]))]
        mask = np.ones(pix_sorted[:, 1].shape, dtype=bool)
        for i in range(len(pix_sorted[:, 1])):
            if i in ind:
                mask[i] = False
        count = 0
        for i in mask:
            if i is False:
                count += 1
        if flag is True:
            psf_spline = LSQUnivariateSpline(x=pix_sorted[mask, 0],
                                             y=pix_sorted[mask, 1],
                                             t=t,
                                             w=weights[mask])
        else:
            psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                         y=pix_sorted[:, 1],
                                         t=t,
                                         w=None)

    return psf_spline, mask


def spline_spectrum(pix_sorted, flag=True, oversample=1, clip=5, num_iter=3):
    """Adapted from "spline_psf" function to fit the spectral dimension
    instead of the PSF dimension. Fits a spline spectrum to a pixel array
    with three columns (wavelength, flux, variance). Also returns
    a list with the clipped pixels as a boolean mask. Note: oversample should
    be large enough to sample on a ~1-2 pixel level. k=1 to avoid overfitting.
    MJ 2023
    """
    t0 = pix_sorted[0, 0] + 1/oversample

    t1 = pix_sorted[-1, 0] - 1/oversample
    t = np.linspace(t0, t1, int(t1-t0)*oversample)
    # Condition to ensure there is atleast 1 data point in between every knot
    mask_t = np.ones(t.shape, dtype=bool)
    for i1 in range(len(t)-1):
        for i2 in pix_sorted[:, 0]:
            if i2>t[i1] and i2<t[i1+1]:
                mask_t[i1] = False
                break

    t = t[mask_t==False]

    weights = np.maximum(1/pix_sorted[:, 2], 0)
    if flag is True:
        psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                         y=pix_sorted[:, 1],
                                         t=t,
                                         w=weights,
                                         k=1)
    else:
        psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                         y=pix_sorted[:, 1],
                                         t=t,
                                         w=None,
                                         k=1)

    limit = clip*pix_sorted[:, 2]**0.5   # "clip"-sigma limit

    for n in range(num_iter):
        deviation = np.abs(psf_spline(pix_sorted[:, 0]) - pix_sorted[:, 1])/limit
        ind = np.argsort(deviation)[::-1][:int(0.05*len(pix_sorted[:, 1]))]
        mask = np.ones(pix_sorted[:, 1].shape, dtype=bool)
        for i in range(len(pix_sorted[:, 1])):
            if i in ind:
                mask[i] = False
        count = 0
        for i in mask:
            if i is False:
                count += 1
        if flag is True:
            psf_spline = LSQUnivariateSpline(x=pix_sorted[mask, 0],
                                             y=pix_sorted[mask, 1],
                                             t=t,
                                             w=weights[mask],
                                             k=1)
        else:
            psf_spline = LSQUnivariateSpline(x=pix_sorted[:, 0],
                                             y=pix_sorted[:, 1],
                                             t=t,
                                             w=None,
                                             k=1)

    return psf_spline, mask


def fit_spline_bivariate(pixel_array, oversample=1, knot_col=10, clip=5, niters=3, verbose=True, **kwargs):
    """Fit a Bivariate spline to pixel arrays
    
    Given a normalized pixel array (in the same form as output from 
    `norm_flux_coo`) this function fit bi-variate spline as a function of
    pixel coordinates and column indices.

    Parameters
    ----------
    pixel_array : ndarray
        Normalized pixel array with pixel coordinates, normalized flux, normalized
        variance, and column indices.
    oversample : int, optional
        Determines the number of knots in pixel coordindates direction. Default number
        of knots is equal to total pixel numbers in aperture (corresponds to `oversample`=1).
        If `oversample` is greater than 1, it will put oversamples*total pixel number knots
        in pixel coordinate direction.
        If `oversample` is an array it will be passed directly to LSQBivariateSpline
        as tx argument: Strictly ordered 1-D sequences of knots coordinates 
    knot_col : int, optional
        Number of knots in column indices direction.
        Default is 10.
        If `knot_col` is an array it will be passed directly to LSQBivariateSpline
        as ty argument: Strictly ordered 1-D sequences of knots coordinates 
    clip : int, optinal
        Number of sigmas to perform sigma clipping while fitting a spline.
        Default is 5.
    niter : int, optional
        Number of iteration to perform
        Default is 3.
    verbose : bool, optional
        Boolean on whether to print details or not.
        Default is True.
    **kwargs :
        Additional keywords provided to LSQBivariateSpline
    
    Returns
    -------
    psf_spline : scipy.interpolate.LSQBivariateSpline object
        Fitted spline object.
    mask : ndarray
        Array containing location of masked points.
    """

    if(isinstance(oversample, int)): 
        x1k, x2k = np.min(pixel_array[:,0]) + 1/oversample, np.max(pixel_array[:,0]) - 1/oversample
        xknots = np.linspace(x1k, x2k, int(x2k-x1k)*int(oversample))
    else: xknots = oversample

    if(isinstance(knot_col, int)): 
        y1k, y2k = np.min(pixel_array[:,3]) + 1, np.max(pixel_array[:,3]) - 1
        yknots = np.linspace(y1k, y2k, int(knot_col))
    else: yknots = knot_col


    # Mask for bad pixels
    mask_bp = np.asarray(pixel_array[:,4], dtype=bool)
    weights = np.maximum(1/pixel_array[:,2], 0)

    psf_spline = LSQBivariateSpline(x=pixel_array[mask_bp,0], y=pixel_array[mask_bp,3],\
        z=pixel_array[mask_bp,1],\
        tx=xknots, ty=yknots,\
        w=weights[mask_bp], **kwargs)

    mask = np.ones(len(pixel_array[:,0]), dtype=bool) * mask_bp
    for i in range(niters):
        # Sigma clipping
        resids = pixel_array[:,1] - psf_spline(pixel_array[:,0], pixel_array[:,3], grid=False)
        limit = np.median(resids[mask]) + (clip*np.std(resids[mask]))
        mask = np.abs(resids) < limit
        mask = mask * mask_bp
        # And spline fitting
        psf_spline = LSQBivariateSpline(x=pixel_array[mask,0], y=pixel_array[mask,3],\
            z=pixel_array[mask,1],\
            tx=xknots, ty=yknots,\
            w=weights[mask], **kwargs)

        if verbose:
            print('Iter {:d} / {:d}: {:.5f} per cent masked.'.format(i+1, niters, 100 - 100*np.sum(mask)/len(pixel_array[:,0])))
    return psf_spline, mask


def extract_star_center(frame, slitrad, ord_pos, mask):
    """This produces array with distance from order center and their flux for an order,
    to which a Gaussian is fit to determine the offset of the stellar trace peak from
    the order center"""
    pix_list = []
    ncols = frame.shape[1]
    for col in range(ncols):
        i0 = int(round(ord_pos[col] - slitrad))
        if mask[col] == False:
            i1 = int(round(ord_pos[col] + 2))
        else:
            i1 = int(round(ord_pos[col] + slitrad))
        if i0 < 0:
            i0 = 0
        if i1 >= frame.shape[0]:
            i1 = frame.shape[0] - 1
        npix = i1-i0
        col_array = np.zeros((npix, 2))
        col_array[:, 0] = np.array(range(i0, i1)) - ord_pos[col]
        col_array[:, 1] = frame[i0:i1, col]
        pix_list.append(col_array)
    num_entries = np.sum([p.shape[0] for p in pix_list])
    pix_array = np.zeros((num_entries, 2))
    entry = 0
    for p in pix_list:
        N = len(p)
        pix_array[entry:(entry+N), :] = p
        entry += N
    model = GaussianModel()
    amp = np.max(pix_array[:, 1])
    result = model.fit(pix_array[:, 1], x=pix_array[:, 0], amplitude=amp, center=0, sigma=3)

    return result.best_values['center']


def calculate_star_offset(frame, slitlen, ord_mat, mask_psf):
    """This function is used to calculate how much the star center is offset
    from the order center. It selects a few orders from the frame and returns the 
    median of their stellar trace centers"""
    orders = np.arange(0, ord_mat.shape[0])
    slitrad = slitlen*0.5
    star_centers = []
    for order in orders:
        star_centers.append(extract_star_center(frame, slitrad, ord_mat[order], mask_psf[order]))
    medoff = np.median(star_centers)
    indlist = np.where(np.abs(star_centers-medoff) >= medoff/2)
    for i in indlist[0]:
        star_centers[i] = medoff

    return star_centers

if __name__ == '__main__':
    print('extract.py')
