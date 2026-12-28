"""Stellar PSF subtraction and planet spectrum extraction for CRIRES+ L/M data.

Run from ``sothis extract`` (or by hand) inside a night's ``extr`` folder::

    python PSF_subtraction_all_rows.py -f <night>/extr/ -obs_num <2 x number of AmB frames> \
        -em betapicb betapicc      # one spectrum per planet, plus its mirror (anti)
    python PSF_subtraction_all_rows.py -f <night>/extr/ -obs_num <N> -em all   # every slit row

Needs the per-frame ``cr2res_util_calib_science_{A,B}m{B,A}_indiv_<n>.fits``,
the trace-wave tables and ``combine_{A,B}.sof`` in ``extr`` and the raw frames
in ``../raw``. Writes, one level above ``extr``:
``postavg_planet_spectrum_bgsub_nomodel_<i>.dat`` (planet i: wavelength, flux,
error, wok), ``postavg_planet_spectrum_bgsub_anti_nomodel_<i>.dat`` (mirror
position, the noise reference) or, with ``-em all``,
``postavg_spectra_all_rows_bgsub_nomodel.dat`` (wavelength, flux, error, wok,
rho_px for every row).

Authors: Markus Janson (2023), with parts from Ansgar Wehrhahn, Gayathri
Viswanath, Alexis Brandeker and Jayshil Patel; major parts by Andrea Barone.
"""

import numpy as np
from astropy.io import fits
from scipy.interpolate import LSQUnivariateSpline, LSQBivariateSpline
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import extract as ex
import pandas as pd
from os.path import dirname, join
import os
import pickle
import multiprocessing as mp
import sys
import argparse
from whereistheplanet.whereistheplanet.whereistheplanet import predict_planet
from planet_positions import signed_separation, with_side
from functools import partial
from astropy.time import Time
from tqdm import tqdm
import warnings
warnings.filterwarnings(category=UserWarning, action="ignore")

# 'all' extraction mode only
EDGE_MARGIN_PX = 1.0 # Margin (px) kept between an extraction window and the edge of the slit
# Star position along an order
MIN_CENTRE_CLIP_PX = 0.5 # Centres closer than this to the median are never clipped
MAX_CENTRE_CLIP_PX = 2.0 # ... and those farther than this always are (the real drift along an order is a few tenths of px)
PEAK_SEARCH_PX = 3.0 # The peak of the centred stellar PSF is searched within this distance from rho = 0
MIN_CENTRE_FRACTION = 0.7 # Below this fraction of good centres the median position is used
EDGE_PERCENTILE = 0.5 # The slit edges are taken as the 0.5 / 99.5 percentiles of rho (robust against stray edge pixels)


GAIN = 2.15        # electrons per count
RON = 5.99 * GAIN  # read noise of one readout, electrons (upper limit)
FLAT = 'cr2res_util_normflat_Open_master_flat.fits'  # normalised flat of the night, made by the reduction


def noise_image(countnames, iext):
    """Error of every pixel of detector ``iext`` in an A-B (or B-A) image, in counts.

    ``countnames``: the raw frames it was made of (both nod positions). Their photon and read
    noise add up. A raw frame is the mean of NDIT readouts, so its variance is divided by NDIT.
    """
    variance = 0.0
    for name in countnames:
        with fits.open(name) as hdul:
            counts, ndit = hdul[iext].data.astype(float), number_of_readouts(hdul[0].header, name)
        variance = variance + (np.abs(counts)*GAIN + RON*RON)/ndit
    return np.sqrt(variance)/GAIN


def number_of_readouts(header, name=''):
    """NDIT of a raw frame; 1, with a warning, if the header has no usable value."""
    ndit = header.get('ESO DET NDIT')
    try:
        if int(ndit) >= 1: return int(ndit)
    except (TypeError, ValueError): pass
    print(f"[WARNING]: {name}: no valid ESO DET NDIT in the header ({ndit!r}); its errors are computed for NDIT = 1")
    return 1


def make_fluxlist(dataname,countnames,calibname,reprname,normname,iext,order,flatname=None):
    """Turn one extension/order of an A-B frame into a list of calibrated pixels.

    Reads the data frame (``dataname``), the raw frames of both nod positions it was
    made of (``countnames``, for the noise), and the A/B trace-wave tables (``calibname``,
    ``reprname``; the wavelength solution is their mean). With ``flatname`` flux and error
    are divided by that normalised flat. Returns an (N, 7) array with one row per
    pixel inside the slit: x, y, rho [px from the trace centre], flux, error,
    wavelength [nm] and flux normalised by the column total.
    """
    wave_hdul = fits.open(calibname) # Read the calib frame
    wave_content = wave_hdul[iext].data
    wave_hdul.close()
    all_center_coeff = wave_content.field('All')
    all_lower_coeff = wave_content.field('Lower')
    all_upper_coeff = wave_content.field('Upper')
    all_tilt_coeff = wave_content.field('SlitPolyB')
    all_shift_coeff = wave_content.field('SlitPolyA')
    all_wl_coeff = wave_content.field('Wavelength')

    center_coeff = all_center_coeff[order,:]
    lower_coeff = all_lower_coeff[order,:]
    upper_coeff = all_upper_coeff[order,:]
    tilt_coeff = all_tilt_coeff[order,:]
    shift_coeff = all_shift_coeff[order,:]
    wl_coeff = all_wl_coeff[order,:]

    repr_hdul = fits.open(reprname)
    repr_content = repr_hdul[iext].data
    repr_hdul.close()
    all_repr_coeff = repr_content.field('Wavelength')
    repr_coeff = all_repr_coeff[order,:]

    wl_coeff = 0.5*(wl_coeff + repr_coeff) # Mix A and B wavelength solution; just seems easiest

    dataext = [0,1,3,5] # In the data frames only, ext. 0 is primary and the data are in exts. 1,3,5

    data_hdul = fits.open(dataname) # Read the image frame
    dataframe = data_hdul[dataext[iext]].data
    header = data_hdul[0].header
    nodthrow = header["ESO SEQ CUMOFFSETY"] # Nod throw in pixels; positive means the slit goes up so the trace goes down. Note: The nod throw is not actually used in the code currently.
    data_hdul.close()

    # Make an uncertainty image based on the raw frames
    eframe = noise_image(countnames, iext)

    if flatname is not None:
        with fits.open(flatname) as flat_hdul:
            flat = flat_hdul[f"CHIP{iext}.INT1"].data.astype(float) # by name: an error image follows every detector
        flat[~(flat > 0)] = np.nan # bad pixels of the flat are left out, like the bad pixels of the data
        dataframe, eframe = dataframe/flat, eframe/flat

    norm_hdul = fits.open(normname)
    normer = norm_hdul[iext].data
    norm_hdul.close()
    normer_wl = normer.field(2+3*order)
    normer_fl = normer.field(0+3*order)
    normer_wl = normer_wl[normer_fl > 0]
    normer_fl = normer_fl[normer_fl > 0]
    normer_fl = normer_fl/np.median(normer_fl)
    
    nrows = dataframe.shape[0] # should always be 2048 for CRIRES data
    ncols = dataframe.shape[1] # Ditto
    nheight = round(upper_coeff[0]-lower_coeff[0])

    xlam = np.linspace(0,ncols-1,ncols)
    yrho = np.linspace(0,nheight-1,nheight)-round(nheight/2)
    xlamv, yrhov = np.meshgrid(xlam,yrho)
    xlamv = np.reshape(xlamv,ncols*nheight) # 2D -> 1D array since it will be a list later
    yrhov = np.reshape(yrhov,ncols*nheight) # Ditto

    xsamp = (xlamv-shift_coeff[0])/shift_coeff[1] + tilt_coeff[0]*yrhov + tilt_coeff[1]*np.multiply(xlamv,yrhov) + tilt_coeff[2]*np.multiply(np.multiply(xlamv,xlamv),yrhov)
    ysamp = yrhov + center_coeff[0] + center_coeff[1]*xlamv + center_coeff[2]*np.multiply(xlamv,xlamv)

    # Knot points, chosen rather arbitrarily.
    tx = np.linspace(min(xsamp)+1,max(xsamp)-1,round(ncols/10)-2)
    ty = np.linspace(min(ysamp)+1,max(ysamp)-1,10)

    # Note: lambda here is still in units of pixels, has not been translated into wavelength.
    lambda_spline = LSQBivariateSpline(xsamp,ysamp,xlamv,tx,ty,kx=2,ky=2)
    rho_spline = LSQBivariateSpline(xsamp,ysamp,yrhov,tx,ty,kx=2,ky=2)

    xframe = np.linspace(0,ncols-1,ncols)
    yframe = np.linspace(0,nrows-1,nrows)
    xframev, yframev = np.meshgrid(xframe,yframe)
    xframev = np.reshape(xframev,ncols*nrows) # 2D -> 1D array since it will be a list later
    yframev = np.reshape(yframev,ncols*nrows) # Ditto

    upper_bound = upper_coeff[0] + upper_coeff[1]*xframev + upper_coeff[2]*np.multiply(xframev,xframev)
    lower_bound = lower_coeff[0] + lower_coeff[1]*xframev + lower_coeff[2]*np.multiply(xframev,xframev)

    datalined = np.reshape(dataframe,ncols*nrows)
    elined = np.reshape(eframe,ncols*nrows)
    booray = ((yframev > lower_bound) & (yframev < upper_bound) & np.isfinite(datalined))

    xlist = xframev[booray]
    ylist = yframev[booray]
    
    lambdalist = lambda_spline(xlist,ylist,grid=False)
    rholist = rho_spline(xlist,ylist,grid=False) 
    fluxlist = datalined[booray]
    elist = elined[booray]

    lambdalist = lambdalist+1 # because the wavelength fit expects the first pixel to have index 1
    # Translate lambdalist into actual wavelength, in units of nm
    lambdalist_wl = wl_coeff[0] + lambdalist*wl_coeff[1] + lambdalist*lambdalist*wl_coeff[2]

    # Create a normalized flux list, nflist and a correspoindgly normalized error, nelist
    inormer = np.interp(lambdalist_wl,normer_wl,normer_fl,left=np.median(normer_fl),right=np.median(normer_fl))
    nflist = fluxlist/inormer
    nelist = elist/inormer
    xyrfeln = np.column_stack((xlist,ylist,rholist,nflist,nelist,lambdalist_wl,inormer))

    wlstep = wl_coeff[1]
    return xyrfeln, wlstep


def get_count_name(aorb,fnr):
    """Return the raw file name of frame ``fnr`` of nod position ``aorb`` ('A'/'B').

    Read from ``combine_<aorb>.sof`` in the current (extr) folder; the file
    itself is expected in ``../raw/``.
    """
    # Get name of the countframe to be used
    list_fname = join(
        os.getcwd(), "combine_"+aorb+".sof"
    )
    fullist = pd.read_table(
        list_fname,
        sep=r"\s+",
        comment="#",
        header=None,
        names=["Filename", "Type"],
    )
    iname = fullist["Filename"][fnr]
    i2name = iname.split('raw/')[1] # Cut the path and only return the actual filename
    return i2name


# Written next to the outputs: files without it (older extractions) have planet and
# anti swapped (all rows: .planet_side_all_rows, rho_px sign flipped); sothis.extraction.planet_side fixes them.
PLANET_SIDE = "minus_sep"
PLANET_SIDE_MARKER = "../.planet_side"


def get_slit_rows():
    """All the rows of the extraction slit, as signed offsets (px) from the trace centre (= where the star is).

    The slit height of every extension/order is nheight = round(upper_coeff[0]-lower_coeff[0]) (same definition as in
    make_fluxlist), covering rho = -round(nheight/2) ... nheight-1-round(nheight/2). Both nod positions (A and B trace
    tables) are used and the union over all extensions/orders is returned, so the grid is identical for every frame.
    """
    rho_lo, rho_hi = np.inf, -np.inf
    for letter in ('A', 'B'):
        with fits.open('cr2res_obs_nodding_trace_wave_'+letter+'.fits') as hdul:
            for iext in range(1,4):
                try:
                    content = hdul[iext].data
                except IndexError:
                    continue
                upper, lower = content.field('Upper'), content.field('Lower')
                for order in range(upper.shape[0]):
                    nheight = round(upper[order,0]-lower[order,0])
                    rho_lo = min(rho_lo, -round(nheight/2))
                    rho_hi = max(rho_hi, nheight-1-round(nheight/2))
    if not np.isfinite(rho_lo):
        raise RuntimeError("Could not read the slit height from the trace tables")
    return np.arange(rho_lo, rho_hi+1, dtype=float)

def compute_wok(ws_anti):
    """True where the anti-spectrum is within 2 local MAD of zero."""

    ws_anti = np.asarray(ws_anti, dtype=float)
    nel = len(ws_anti)
    madv = np.full(nel, np.nan)

    for kl in range(nel):
        limlo = max(kl - 500, 0)
        limhi = min(kl + 501, nel)

        window = ws_anti[limlo:limhi]
        finite = np.isfinite(window)

        if np.any(finite):
            local_median = np.nanmedian(window)
            madv[kl] = np.nanmedian(
                np.abs(window - local_median)
            )

    return (
        np.isfinite(ws_anti)
        & np.isfinite(madv)
        & (np.abs(ws_anti) <= 2.0 * madv)
    )


def weighted_mean(fvals, evals):
    """Inverse-variance mean over frames and its error, for one wavelength bin.

    Frames without data in this bin (NaN, or the 1e6 error of an empty bin) are
    left out, so one failed frame does not blank the bin. Returns (nan, 1e6) if
    no frame has data.
    """
    good = np.isfinite(fvals) & np.isfinite(evals) & (evals > 0) & (evals < 1e5)
    if not np.any(good):
        return np.nan, 1e6
    weights = 1.0 / evals[good]**2
    return np.sum(fvals[good] * weights) / np.sum(weights), np.sqrt(1.0 / np.sum(weights))


def fit_star_position(psf_maxs):
    """Cubic fit of the star position along one order, robust against failed Gaussian fits.

    psf_maxs: one row per wavelength chunk (wavelength, centre [px], variance of the centre, amplitude).
    When the star is faint some Gaussians lock onto noise spikes, far from the star and with a tiny
    variance. Only the centres close to the median are used, no point can have more than a few times the
    typical weight, and if too few centres agree the median position is used for the whole order.
    Returns the cubic coefficients (None if there is nothing to fit) and the rows used.
    """
    good = np.isfinite(psf_maxs[:, 1:3]).all(axis=1) & (psf_maxs[:, 2] > 0) if len(psf_maxs) else []
    psf_maxs = psf_maxs[good] if len(psf_maxs) else psf_maxs
    if len(psf_maxs) < 5:
        return None, psf_maxs
    centre = np.median(psf_maxs[:, 1])
    dev = np.abs(psf_maxs[:, 1] - centre)
    near = dev < np.clip(10 * 1.4826 * np.median(dev), MIN_CENTRE_CLIP_PX, MAX_CENTRE_CLIP_PX)
    constant = np.array([0.0, 0.0, 0.0, centre])
    if np.sum(near) < 5 or np.mean(near) < MIN_CENTRE_FRACTION:
        return constant, psf_maxs[near] if np.any(near) else psf_maxs
    used = psf_maxs[near]
    sigma = np.maximum(used[:, 2], 0.2 * np.median(used[:, 2]))
    try:
        popt, _ = curve_fit(Cubic, used[:, 0], used[:, 1], sigma=sigma)
    except RuntimeError:
        return constant, used
    if np.max(np.abs(Cubic(used[:, 0], *popt) - centre)) > MAX_CENTRE_CLIP_PX:
        return constant, used
    return popt, used


def extraction_loop(iframenr, pl_sep_px, specmode, norm, knots, plot, nhalf, all_rows=False, flat=False):
    """PSF-subtract one A-B frame and extract the planet (or every row's) spectrum.

    iframenr: frame index (0..2*nhalf-1; the first half are AmB, the second BmA).
    pl_sep_px: separations [px] to extract at (the planets, or every slit row).
    specmode: wavelength setting (e.g. 'L3262', 'M4368'); sets the order count.
    norm: 2D spline in normalised column flux (True) or wavelength (False).
    knots: equally spaced (True) or uniform spline knots.
    plot: save check plots.
    all_rows: extract every row (no mirror/anti extraction needed).
    flat: divide the images by the normalised flat of the night.

    For each extension and order: fit and remove the stellar PSF (1D median
    spline, star centring, sky background, 2D spline), then average the
    residual flux in a ``subslit`` window around each separation and, unless
    ``all_rows``, around the mirrored separation (the anti spectrum).
    Returns an (n_pixels, 7, n_positions) array: wavelength, flux, error,
    extension, order, anti flux, anti error.
    """
    # NOTE: M-band might be wrongly normalized right now due to the integration time - fix if so.
    # Number of extension is 1-3 for CRIRES+ (except data, but that is remapped from 1-3)
    # Number of order is usually 0-5 for CRIRES+ in L-band, 1-4 in M-band (re-map)
    nexts = 4 # Amount of extensions, plus 1
    norders = 6 # Amount of orders, altered later if M-band
    planets = list(range(len(pl_sep_px))) # Just labels, one per extraction position (planets, or rows if all_rows)

    if specmode in ('M4318', 'M4368'):
        norders = 5
    elif specmode == 'M4187':
        norders = 5

    if int(iframenr) <= (nhalf-1):
        lead_letter = 'A'
        bg_letter = 'B'
        framenr = int(iframenr)
    else:
        lead_letter = 'B'
        bg_letter = 'A'
        framenr = int(iframenr)-nhalf

    normname = 'cr2res_obs_nodding_extracted_combined.fits'
    dataname = 'cr2res_util_calib_science_'+lead_letter+'m'+bg_letter+'_indiv_'+str(framenr)+'.fits'
    countnames = ['../raw/'+get_count_name(letter,framenr) for letter in (lead_letter, bg_letter)]
    calibname = 'cr2res_obs_nodding_trace_wave_'+lead_letter+'.fits'
    reprname = 'cr2res_obs_nodding_trace_wave_'+bg_letter+'.fits'

    # Initialize the lists that store the spectra of each extension and order
    wl_lib = {planet_name: [] for planet_name in planets}
    spec_lib = {planet_name: [] for planet_name in planets}
    err_lib = {planet_name: [] for planet_name in planets}
    anti_lib = {planet_name: [] for planet_name in planets}
    e_anti_lib = {planet_name: [] for planet_name in planets}
    ext_lib = {planet_name: [] for planet_name in planets}
    order_lib = {planet_name: [] for planet_name in planets}

    # Orders traced on every chip. A partial edge order found on some chips
    # only (e.g. L3244 order 1 on chips 2 and 3) would shift the row index of
    # the other orders on those chips; ``map_order`` is the row of the
    # trace/extraction table, ``order`` the position among the common orders.
    with fits.open(calibname) as tw_hdul:
        chip_orders = [list(tw_hdul[e].data['Order']) for e in range(1, nexts)]
    common_orders = set.intersection(*map(set, chip_orders))

    for iext in range(1,nexts):
        rows = [i for i, o in enumerate(chip_orders[iext-1]) if o in common_orders]
        for order, map_order in enumerate(rows[:norders]):
            print("Extension, order, frame:")
            print([iext,order,framenr])

            try:
                xyrfeln, wlstep = make_fluxlist(dataname, countnames, calibname, reprname, normname, iext, map_order, flatname=FLAT if flat else None)
            except IndexError:
                print(f'[WARNING]: Chip {iext}, order {order} not avaiable')
                continue

            # PSF subtraction
            # ===============

            # As a very first step, do a 1D fit (rho only) to a median box-filtered version for bad pixel removal

            rfe = xyrfeln[:,2:5]
            sort_arr = rfe[rfe[:, 0].argsort(), :]
            sort_new = []
            i = 0
            while i < len(sort_arr)-99:
                x = sort_arr[:, 0][i+50]
                y = np.median(sort_arr[:, 1][i:i+100])
                z = np.median(sort_arr[:, 2][i:i+100]) # Median of errors rather than scatter of points to avoid bp influence
                sort_new.append([x, y, z])
                i += 100
            if not sort_new:
                print(f"[WARNING]: Chip {iext}, order {order}: fewer than 100 pixels, skipped")
                continue
            sort_new = np.vstack(sort_new)
            try: psf_spline, mask = ex.spline_psf(sort_new, flag=True, oversample=1)
            except ValueError:
                print(f"[ WARNING ]: Chip {iext}, order {order} do not respect Schoenberg-Whitney conditions")
                continue
            resv = abs(rfe[:,1]-psf_spline(rfe[:,0]))
            boo_ok = resv/rfe[:,2] < 15 # Bad pixel mask, good=True, bad=False

            # masking the data with huge errors
            rfel = xyrfeln[:, 2:6]
            mask_err = np.abs(rfel[:,2] - np.median(rfel[:,2])) < 3*np.median(rfel[:,2]) # I use the median because the std gets crazy high in some orders
            rfel = rfel[mask_err, :]

            # find the maximum of the above spline and shift rho so that it is centered on the star
            sort_lambda = rfel[rfel[:, -1].argsort(), :]
            psf_maxs = []
            i = 500 # skip the first values
            n = 1
            step = 300 # determines the width of the chunks
            skip = 0
            # Loop over the dispertion direction considering chuncks of wavelength
            with tqdm(total=len(sort_lambda), desc='Fitting Gaussians', unit='pix') as pbar:
                while i < len(sort_lambda) - (step-1):

                    sort_rho = sort_lambda[i:i+step, :3]
                    path = f'../plots/gaussian_{n:04d}.png'
                    sort_rho = sort_rho[sort_rho[:, 0].argsort(), :]
                    try:
                        popt, pcov = curve_fit(Gaussian, sort_rho[:,0], sort_rho[:,1], p0=[sort_rho[:,1].max(), sort_rho[np.argmax(sort_rho[:,1]),0], 1])
                        xs = np.linspace(sort_rho[0,0], sort_rho[-1,0], 1000)
                        psf_maxs.append([np.median(sort_lambda[i:i+step, 3]), popt[1], pcov[1,1], popt[0]])
                        if(plot):
                            plt.errorbar(sort_rho[:,0], sort_rho[:,1], sort_rho[:,2], fmt='o', ms=3)
                            plt.plot(xs, Gaussian(xs, *popt), 'r-')
                            plt.savefig(path, format='png')
                            plt.close()

                        i += step
                        n += 1
                        pbar.update(step)

                    except RuntimeError:
                        i += step
                        n += 1
                        skip += 1
                        pbar.update(step)
                        continue

            if(skip > 0): print(f'[WARNING]: Impossible to fit {skip} Gaussians')

            # deriving the shif as a function of the wavelength
            psf_maxs = np.array(psf_maxs)
            popt, psf_maxs = fit_star_position(psf_maxs)
            if popt is None:
                print("[WARNING]: Impossible to fit cubic function to PSFs")
                continue
            xs = np.linspace(psf_maxs[0,0], psf_maxs[-1,0], 1000)

            if(plot):
                # saving all the images in a movie
                cmd = (
                    f"ffmpeg -y -framerate 25 -i ../plots/gaussian_%04d.png "
                    f"-c:v libx264 -pix_fmt yuv420p -crf 18 "
                    f"-vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' ../plots/gaussians_f{iframenr}_d{iext}_o{order}.mp4"
                )
                os.system(cmd + " > /dev/null 2>&1")
                for filename in os.listdir('../plots/'):
                    if (filename.startswith('gaussian_')) & (filename.endswith('png')): os.unlink(f'../plots/{filename}')

                # plotting the shift fit
                path = f'../plots/spline_shift_f{iframenr}_d{iext}_o{order}.png'
                plt.errorbar(psf_maxs[:,0], psf_maxs[:,1], psf_maxs[:,2], fmt='o', ms=4, capsize=3, markeredgecolor='darkblue', color='royalblue', ecolor='darkblue', label='Extracted data')
                plt.plot(xs, Cubic(xs, *popt), 'r-', label='Fitted polynom')
                plt.xlabel(r'$\lambda \ [\AA]$')
                plt.ylabel(r'$\Delta ρ \ $ [arcsec]')
                plt.title(f'Spline shift - frame {iframenr} detector {iext} order {order}')
                plt.legend()
                plt.savefig(path, format='png')
                plt.close()

            # Peak of the stellar PSF. The spline is only valid inside the slit, so it is evaluated at the original
            # positions (rfe is a view of xyrfeln: after the shift below they could lie outside the fitted range)
            starmax = np.max(psf_spline(rfe[:,0]))

            # applying the corrections
            psf_center_rho = Cubic(xyrfeln[:,5], *popt)
            xyrfeln[:,2] -= psf_center_rho

            # Re-normalize the stellar PSF to peak at 1
            xyrfeln[:,3] = xyrfeln[:,3]/starmax
            xyrfeln[:,4] = xyrfeln[:,4]/starmax

            # background subtraction based on the sky at 25-30 pixels from stellar center
            minwl = np.min(xyrfeln[:,5])
            maxwl = np.max(xyrfeln[:,5])
            nstep = round((maxwl-minwl)/wlstep)
            for kwl in range(0,nstep):
                lowl = minwl+kwl*wlstep
                hiwl = minwl+(kwl+1)*wlstep
                inthebox = (xyrfeln[:,5] >= lowl) & (xyrfeln[:,5] < hiwl) & boo_ok
                inthesubbox = inthebox & (abs(xyrfeln[:,2]) >= 25) & (abs(xyrfeln[:,2]) <= 30)
                if np.sum(inthesubbox) >= 5: # There should be at least 5 ok sky pixels for bg subtraction to take place
                    xyrfeln[inthebox,3] -= np.median(xyrfeln[inthesubbox,3])

            # Second step, do a 2D fit to the normalized data to estimate the stellar PSF for the first time.
            # At this point, we don't care that the planet is in the data - we'll use the PSF for modelling the
            # planet, and for that purpose the satellite PSF from the "sub-planet" is negligible.

            rfel = xyrfeln[:,2:6]
            rfelb = np.column_stack((rfel,boo_ok))
            if(norm): rfelb[:,3] = xyrfeln[:,6] # switch to consider the wavelenght or the total fluxed per column for the spline fit

            if(knots): # switch to define uniform or equally spaced knots
                sort_y = rfelb[rfelb[:, 3].argsort(), 3]
                knot_col = np.array((np.quantile(sort_y, 0.25), np.quantile(sort_y, 0.5), np.quantile(sort_y, 0.75)))
            else: knot_col=3

            try:
                psf_spline, mask = ex.fit_spline_bivariate(rfelb, oversample=10, knot_col=knot_col)
            except ValueError as exc:
                print(
                    f"[WARNING] Skipping frame {iframenr}, "
                    f"chip {iext}, order {order}: "
                    f"2D PSF spline could not be fitted: {exc}",
                    flush=True,
                    )
                continue
            onlystar_f = xyrfeln[:,3]

            # Third step: Make another 1D PSF spline fit, which will later be used for extracting the planet signal. 
            # For this purpose, we only include certified "good" pixels. Very similar to step 1, but no median filtering. 
            # Also evaluate maximum of the spline and the rho where it occurs.

            rfe_onlystar = np.column_stack((xyrfeln[mask,2],onlystar_f[mask],xyrfeln[mask,4]))
            sort_arr = rfe_onlystar[rfe_onlystar[:, 0].argsort(), :]
            # Ugly fix for ugly edge pixels
            if(sort_arr[0,0] < np.median(sort_arr[:,0]) - 3*np.std(sort_arr[:,0])):
                wshort = (sort_arr[:,0] > -29.0)
                short_arr = sort_arr[wshort,:]
            else: short_arr = sort_arr

            try:
                psf_spline_1d, shortmask = ex.spline_psf(short_arr, flag=True, oversample=10)
            except ValueError:
                print("[WARNING]: 1D spline not computed")
                np.save("i_am_error_"+str(framenr)+lead_letter+"_"+str(iext)+"_"+str(order)+".npy",sort_arr)
                continue


                       
            # The star has been centred at rho = 0 above: its peak is searched there only. Over the whole slit, a noise
            # spike at the edge could be taken for a faint star, and the PSF would then be extrapolated outside the slit
            xs_dense = np.linspace(max(short_arr[0,0], -PEAK_SEARCH_PX), min(short_arr[-1,0], PEAK_SEARCH_PX), 2000)
            tmpeval = psf_spline_1d(xs_dense) 
            max1d = tmpeval.max() 
            psfcenter1d = xs_dense[tmpeval.argmax()]

            # checking that the PSF is centred in zero and normalised
            if(plot):
                sort_lambda = rfel[rfel[:, -1].argsort(), :]
                sort_rhos = [sort_lambda[step:step*2, :3], sort_lambda[-step*2:-step, :3]]
                path = f'../plots/f{iframenr}_d{iext}_o{order}_check.png'

                for element in sort_rhos:
                    sort_rho = element
                    sort_rho = sort_rho[sort_rho[:, 0].argsort(), :]
                    try: popt, pcov = curve_fit(Gaussian, sort_rho[:,0], sort_rho[:,1], p0=[sort_rho[:,1].max(), sort_rho[np.argmax(sort_rho[:,1]),0], 1])
                    except RuntimeError:
                        print('[WARNING]: Optimal parameters not found for the check')
                        continue
                    xs = np.linspace(sort_rho[0,0], sort_rho[-1,0], 1000)

                    plt.errorbar(sort_rho[:,0], sort_rho[:,1], sort_rho[:,2], fmt='o', ms=3)
                    plt.plot(xs, Gaussian(xs, *popt), 'r-')

                plt.vlines(x=0, ymin=-1, ymax=5, colors='k')
                plt.ylim(bottom=np.min(sort_rho[:,1])-0.05, top=np.max(sort_rho[:,1])+0.05)
                plt.savefig(path, format='png')
                plt.close()

            # Forth step: Iteratively subtract a stellar PSF from the star+planet data, then extract the planet signal,
            # then subtract that signal from the star+planet data, then make a new stellar PSF and subtract that from the star+planet data, etc.

            posterity_onlystar = onlystar_f

            rfelb_os = rfelb
            rfelb_os[:,1] = onlystar_f
            rfelb_os[:,4] = mask
            subslit = 2.5

            try:
                psf_spline, mask2 = ex.fit_spline_bivariate(rfelb_os, oversample=10, knot_col=knot_col)
            except ValueError as exc:
                print(
                    f"[WARNING] Skipping frame {iframenr}, "
                    f"chip {iext}, order {order}: "
                    f"second 2D PSF spline could not be fitted: {exc}",
                    flush=True,
                    )
                continue
            if(norm):
                onlyplanet_f = xyrfeln[:,3] - psf_spline(xyrfeln[:,2],xyrfeln[:,6],grid=False) # Remove stellar contribution
                rfelb_os[:,3] = rfel[:,3]
            else: onlyplanet_f = xyrfeln[:,3] - psf_spline(xyrfeln[:,2],xyrfeln[:,5],grid=False)
            onlyplanet_short = onlyplanet_f[mask]

            # Quantities that do not depend on the extraction position
            minwl = np.min(xyrfeln[:,5])
            maxwl = np.max(xyrfeln[:,5])
            nstep = round((maxwl-minwl)/wlstep)
            medwl = 0.5*((minwl+np.arange(nstep)*wlstep)+(minwl+(np.arange(nstep)+1)*wlstep))
            vext = iext*np.ones(nstep)
            vorder = order*np.ones(nstep)
            empty_spec = np.zeros(nstep) # Used for the positions that lie outside the slit (all_rows only)
            empty_err = np.full(nstep, 1e6)

            if all_rows:
                # Rows whose extraction window would stick out of the slit of THIS extension/order are not extracted (border)
                rho_lo, rho_hi = np.percentile(rfelb[mask,0], [EDGE_PERCENTILE, 100-EDGE_PERCENTILE])
                c_min = rho_lo + EDGE_MARGIN_PX + subslit # Smallest allowed window centre
                c_max = rho_hi - EDGE_MARGIN_PX - subslit # Largest allowed window centre
                n_ok = int(np.sum((psfcenter1d+pl_sep_px >= c_min) & (psfcenter1d+pl_sep_px <= c_max)))
                print(f"[ROWS] frame {framenr}, ext {iext}, order {order}: {n_ok} of {len(pl_sep_px)} rows inside the slit")

            # for loop for all the extraction positions (the planets, or all the rows)
            for i, sep in enumerate(pl_sep_px):
                if all_rows and not (c_min <= psfcenter1d + sep <= c_max):
                    # Nothing to extract here: every bin is "empty" (error 1e6, as for any other empty bin)
                    wl_lib[planets[i]].append(medwl)
                    spec_lib[planets[i]].append(empty_spec)
                    err_lib[planets[i]].append(empty_err)
                    ext_lib[planets[i]].append(vext)
                    order_lib[planets[i]].append(vorder)
                    continue

                rho_plcen = rfelb[:,0] - psfcenter1d - sep # rho relative to the center of the planet PSF
                rho_plcen = rho_plcen[mask] # Mask is pre-applied for the artificial slit, since spec_spline_1d doesn't take an input mask
                rlfe_slit_tmp = np.column_stack((rfelb_os[mask,0],rfelb_os[mask,3],rfelb_os[mask,1],rfelb_os[mask,2]))
                rlfe_slit = rlfe_slit_tmp[abs(rho_plcen) < subslit,:] # Only include pixels in a short artifical slit centered on planet
                psfeval_1d = psf_spline_1d(rlfe_slit[:,0] - sep) # psf_spline_1d already peaks at psfcenter1d, so this is centred on the slit window (rho = psfcenter1d + sep)
                psfeval_1d /= max1d # Normalize so that the peak is 1
                rlfe_slit[:,3] = np.divide(rlfe_slit[:,3],psfeval_1d) # Errors are normalized by PSF value, the corresponding norm of the actual flux is done inside the loop below
                rlfe_slit[:,2] = np.divide(onlyplanet_short[abs(rho_plcen) < subslit],psfeval_1d) # Fluxes normalized by PSF value
                lfe_slit = rlfe_slit[:,1:4]
                if not all_rows: # the mirrored position is not needed when all the rows are extracted: anti(+s) = row(-s)
                    rho_antipl = rfelb[:,0] - psfcenter1d + sep
                    rho_antipl = rho_antipl[mask]
                    anti_slit = rlfe_slit_tmp[abs(rho_antipl) < subslit,:]
                    psfeval_anti = psf_spline_1d(anti_slit[:,0] + sep) # peaks at psfcenter1d - sep, the centre of the mirrored window
                    psfeval_anti /= max1d
                    anti_slit[:,3] = np.divide(anti_slit[:,3],psfeval_anti)
                    anti_slit[:,2] = np.divide(onlyplanet_short[abs(rho_antipl) < subslit],psfeval_anti)
                    anti_lfe_slit = anti_slit[:,1:4]
                planet_ext = np.zeros(nstep)
                e_planet_ext = np.zeros(nstep)
                anti_ext = np.zeros(nstep)
                e_anti_ext = np.zeros(nstep)
                for kwl in range(0,nstep):
                    lowl = minwl+kwl*wlstep
                    hiwl = minwl+(kwl+1)*wlstep

                    inthebox = (lfe_slit[:,0] >= lowl) & (lfe_slit[:,0] < hiwl)
                    if np.sum(inthebox) > 0:
                        fvals = lfe_slit[inthebox,1]
                        evals = lfe_slit[inthebox,2]
                        planet_ext[kwl] = np.sum(np.divide(fvals,np.multiply(evals,evals)))/np.sum(1/np.multiply(evals,evals)) # Weighted average
                        e_planet_ext[kwl] = np.sqrt(1/np.sum(1/np.multiply(evals,evals)))
                    else:
                        planet_ext[kwl] = planet_ext[kwl-1] if kwl > 0 else 0.0
                        e_planet_ext[kwl] = 1e6 # For now, just setting the error ridiculously high instead of setting flux to NaN.
                    if not all_rows:
                        inthebox = (anti_lfe_slit[:,0] >= lowl) & (anti_lfe_slit[:,0] < hiwl)
                        if np.sum(inthebox) > 0:
                            fvals = anti_lfe_slit[inthebox,1]
                            evals = anti_lfe_slit[inthebox,2]
                            anti_ext[kwl] = np.sum(np.divide(fvals,np.multiply(evals,evals)))/np.sum(1/np.multiply(evals,evals))
                            e_anti_ext[kwl] = np.sqrt(1/np.sum(1/np.multiply(evals,evals)))
                        else:
                            anti_ext[kwl] = anti_ext[kwl-1] if kwl > 0 else 0.0
                            e_anti_ext[kwl] = 1e6

                # Store the extracted spectra and ancillary information before moving on to next ext./order
                # (numpy blocks, concatenated at the end: much lighter than python lists when there are many rows)
                wl_lib[planets[i]].append(medwl)
                spec_lib[planets[i]].append(planet_ext)
                err_lib[planets[i]].append(e_planet_ext)
                ext_lib[planets[i]].append(vext)
                order_lib[planets[i]].append(vorder)
                if not all_rows:
                    anti_lib[planets[i]].append(anti_ext)
                    e_anti_lib[planets[i]].append(e_anti_ext)

            if (iext == 1) & (order == 0): # Save onlyplanet-data for the first ext and order for each frame, useful for debugging purposes
                xyrfelo = np.column_stack((xyrfeln, onlyplanet_f))
                np.save(f"xyrfelon_{int(iframenr)}_1_0.npy",xyrfelo)


            print("======================================================================================")

    # Save to pkl (pickle) file

    # To recover the data from pkl file:


    cat = lambda blocks: np.concatenate(blocks) if len(blocks) > 0 else np.array([]) # Join the blocks of all the extensions/orders
    extracted_frame = np.zeros((sum(len(b) for b in wl_lib[planets[0]]), 7, len(planets)))

    for i, planet in enumerate(planets):
        # Convert lists of blocks to arrays
        a_wl_lib     = cat(wl_lib[planet])
        a_spec_lib   = cat(spec_lib[planet])
        a_err_lib    = cat(err_lib[planet])
        a_ext_lib    = cat(ext_lib[planet])
        a_order_lib  = cat(order_lib[planet])
        a_anti_lib   = cat(anti_lib[planet]) if not all_rows else np.zeros_like(a_wl_lib) # not used if all_rows
        a_e_anti_lib = cat(e_anti_lib[planet]) if not all_rows else np.full_like(a_wl_lib, 1e6) # not used if all_rows

        sortvec = a_wl_lib.argsort()
        a_wl_lib = a_wl_lib[sortvec]
        a_spec_lib = a_spec_lib[sortvec]
        a_err_lib = a_err_lib[sortvec]
        a_ext_lib = a_ext_lib[sortvec]
        a_order_lib = a_order_lib[sortvec]
        a_anti_lib = a_anti_lib[sortvec]
        a_e_anti_lib = a_e_anti_lib[sortvec]

        extracted_frame[:,:,i] = np.column_stack((a_wl_lib,a_spec_lib,a_err_lib,a_ext_lib,a_order_lib,a_anti_lib,a_e_anti_lib))

    print(f"[FRAME DONE] {iframenr}", flush=True) # progress marker read by 'sothis --jobs'
    return extracted_frame

def Gaussian(x, A, mu, sigma):
    """Gaussian with amplitude A, centre mu and width sigma."""
    return A * np.exp(-(x - mu)**2 / (2 * sigma**2))

def Cubic(x, A, B, C, D):
    """Cubic polynomial A*x**3 + B*x**2 + C*x + D."""
    return A * x**3 + B * x**2 + C * x + D


try:
   mp.set_start_method('spawn', force=True)
except RuntimeError:
   pass

def multi_extraction_loops(frameids, pl_sep_px, norm, knots, plot, specmode, nthreads, all_rows=False, flat=False):
    """Run :func:`extraction_loop` on every frame in parallel.

    The pool size is ``nthreads`` capped by ``SOTHIS_PROCESSES`` (or the number
    of CPU cores). Returns the list of per-frame arrays in frame order.
    """
    worker = partial(extraction_loop, norm=norm, knots=knots, plot=plot, specmode=specmode, pl_sep_px=pl_sep_px, nhalf=int(nthreads/2), all_rows=all_rows, flat=flat)
    nproc = min(nthreads, int(os.environ.get('SOTHIS_PROCESSES', 0)) or os.cpu_count() or 1)
    with mp.Pool(nproc) as p:
        result_list = p.map(worker, frameids)

    return result_list


# Make list of frame numbers and call multi_extraction_loops

if __name__ == '__main__': # This statement is for avoiding collisions in the multiprocessing

    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser()
        parser.add_argument("-f", "--folder", type=str, help="The complete path to the folder containing the reduced data.", default='/Cleaned_Data/2025-09-30_L3412/extr/')
        parser.add_argument("-ntf", "--normalised-total-flux", type=bool, help="2D spline fit done using wavelenght or normalised total flux per column", default=True)
        parser.add_argument("-k", "--knots", type=bool, help="Equally spaced or uniform spline fit knots", default=True)
        parser.add_argument("-obs_num", "--observations", type=int, help="Number of observations (*Amb*.fits file times 2)", default=146)
        parser.add_argument("-s", "--show", type=bool, help="Save additional check plots", default=False)
        parser.add_argument("--flat", action="store_true", help=f"Divide the images by the normalised flat of the night ({FLAT})")
        parser.add_argument("-em", "--extraction-mode", nargs='+', default=['all'],
                            help="'all': extract one spectrum for every row of the slit (detection map), saved in one single file. "
                                 "Otherwise: name(s) of the planet(s) to extract at their predicted separation, one file per planet. Default: all")
        args = parser.parse_args()
        if 'all' in args.extraction_mode and len(args.extraction_mode) > 1:
            parser.error("--extraction-mode: 'all' cannot be combined with planet names")
        folder = args.folder
        norm = args.normalised_total_flux
        knots = args.knots
        nruns = args.observations
        plot = args.show
        extraction_mode = args.extraction_mode

    vnum = []
    for ks in range(0,nruns): vnum.append(str(ks))

    print(f'Changing directory to {folder}')
    os.chdir(folder)
    all_rows = (extraction_mode == ['all'])
    planets = extraction_mode # (the planets are not used if all_rows)
    date = folder.split('/')[-3] if(folder.split('/')[-1]=='') else folder.split('/')[-2]
    print(date)
    print(date.split('_')[0])
    specmode = date.split('_')[-1]
    date = Time(date.split('_')[0])
    pix_scale = 0.056
    if all_rows:
        pl_sep_px = get_slit_rows() # One extraction per row of the slit, same grid for every frame
        print(f"All-rows mode: {pl_sep_px.size} rows in the grid, from {pl_sep_px[0]:+g} to {pl_sep_px[-1]:+g} px")
    else:
        pl_sep = []
        pl_sep_px = np.zeros(len(planets))
        for i,planet in enumerate(planets):
            sep_mas = signed_separation(planet, date.strftime('%Y-%m-%d')) # planets whereistheplanet does not know
            if sep_mas is None:
                _, _, separation, position_angle = predict_planet(planet, date)
                sep_mas = with_side(planet, float(separation[0]), float(position_angle[0]))
                if sep_mas < 0: print(f'{planet}: {sep_mas:+.1f} mas (negative: side opposite to planet b)')
            else: print(f'{planet}: {sep_mas:+.1f} mas from published astrometry (negative: side opposite to planet b)')
            pl_sep.append(float(sep_mas/1000))
            pl_sep_px[i] = np.array(pl_sep[i])/pix_scale

    print("======================================================================================")
    print("================================== PSF SUBTRACTION ===================================")
    print("======================================================================================")
    print(f"[FRAMES] {len(vnum)}", flush=True) # progress marker: number of frames to extract

    all_spectra = multi_extraction_loops(vnum, norm=norm, knots=knots, plot=plot, specmode=specmode, pl_sep_px=pl_sep_px, nthreads=nruns, all_rows=all_rows, flat=args.flat)

    if all_rows:
        # Rows that have data in each frame (a short frame simply contributes to fewer rows; the final output has every row that at least one frame has)
        n_data = np.array([int(np.sum(np.any(fr[:,2,:] < 1e5, axis=0))) for fr in all_spectra])
        print(f"Rows with data per frame: min {n_data.min()}, max {n_data.max()} (grid: {pl_sep_px.size})")
        short = [f for f in range(nruns) if n_data[f] < 0.9*n_data.max()]
        if short: print(f"[WARNING] Frames with unusually few rows (check them): {short} -> {n_data[short]}")
        ws_rows = {} # row offset -> (weighted spectrum, weighted error)

    # Unpack the list of 2D arrays to make collapsable spectra
    for i_pl in range(len(pl_sep_px)): # number of planets (or rows)
        for framenr in range(0,nruns):

            ex_frame = all_spectra[framenr]

            wl_lib = ex_frame[:,0,i_pl]
            spec_lib = ex_frame[:,1,i_pl]
            err_lib = ex_frame[:,2,i_pl]
            ext_lib = ex_frame[:,3,i_pl]
            order_lib = ex_frame[:,4,i_pl]
            if not all_rows:
                anti_lib = ex_frame[:,5,i_pl]
                e_anti_lib = ex_frame[:,6,i_pl]

            if framenr == 0:
                ref_wl =  wl_lib
                ref_ext = ext_lib
                ref_order = order_lib
                ntot = ref_wl.size
                all_spec_lib = np.zeros((nruns,ntot))
                all_err_lib = np.zeros((nruns,ntot))
                if not all_rows:
                    all_anti_lib = np.zeros((nruns,ntot))
                    all_e_anti_lib = np.zeros((nruns,ntot))

            spec_lib = np.interp(ref_wl,wl_lib,spec_lib, left=np.nan, right=np.nan)
            err_lib = np.interp(ref_wl,wl_lib,err_lib, left=np.nan, right=np.nan)

            all_spec_lib[framenr,:] = spec_lib
            all_err_lib[framenr,:] = err_lib
            if not all_rows:
                anti_lib = np.interp(ref_wl,wl_lib,anti_lib, left=np.nan, right=np.nan)
                e_anti_lib = np.interp(ref_wl,wl_lib,e_anti_lib, left=np.nan, right=np.nan)
                all_anti_lib[framenr,:] = anti_lib
                all_e_anti_lib[framenr,:] = e_anti_lib

        if all_rows and not np.any(all_err_lib < 1e5): # (NaN compares False)
            continue # No frame has data on this row (border row): nothing to average, the row is not saved

        # Acquire a weighted mean and corresponding error
        ws_spec = np.zeros(ntot)
        ws_err = np.zeros(ntot)
        ws_anti = np.zeros(ntot)
        ws_e_anti = np.zeros(ntot)


        for kpx in range(ntot):
            ws_spec[kpx], ws_err[kpx] = weighted_mean(all_spec_lib[:, kpx], all_err_lib[:, kpx])
            if not all_rows:
                ws_anti[kpx], ws_e_anti[kpx] = weighted_mean(all_anti_lib[:, kpx], all_e_anti_lib[:, kpx])

        if all_rows:
            ws_rows[float(pl_sep_px[i_pl])] = (ws_spec, ws_err) # wok is computed below, once all the rows are known (it needs the mirror row)
            continue

        # PLANET SIDE: the planet sits at rho = psfcenter - sep, i.e. in the window
        # this code calls "anti" (MARK A). The old analysis compensated by reading the
        # _anti_ file as the planet; SOTHIS reads the plain file as the planet, so the
        # two spectra are written the other way round here (same side as pycrires).
        planet_spec, planet_err = ws_anti, ws_e_anti
        mirror_spec, mirror_err = ws_spec, ws_err
        wok = compute_wok(mirror_spec) # from the noise (mirror) spectrum

        wl_spec_err_wok = np.column_stack((ref_wl,planet_spec,planet_err,wok))
        df = pd.DataFrame(wl_spec_err_wok)
        df.to_csv(f'../postavg_planet_spectrum_bgsub_nomodel_{i_pl}.dat',index=False,header=False,sep=' ')

        # The anti-spectrum (mirror position, same separation on the other side of the star) is the noise reference.
        wl_spec_err_anti = np.column_stack((ref_wl,mirror_spec,mirror_err,wok))
        df2 = pd.DataFrame(wl_spec_err_anti)
        df2.to_csv(f'../postavg_planet_spectrum_bgsub_anti_nomodel_{i_pl}.dat',index=False,header=False,sep=' ')
        with open(PLANET_SIDE_MARKER, 'w') as fh: fh.write(PLANET_SIDE + '\n')

    if all_rows:
        # ONE file with every row: wave, flux, error, wok, rho_px (signed offset from the star, in pixels).
        # The anti-spectrum of row +s is the spectrum of row -s, so wok(s) is computed from the mirror row (wok = 0 if the mirror row does not exist,
        # or where it has no data). Bins where no frame had data are saved as NaN.
        rows_blocks = []
        for s in sorted(ws_rows):
            ws_spec, ws_err = ws_rows[s]
            if -s in ws_rows:
                mirror_spec, mirror_err = ws_rows[-s]
                wok = compute_wok(mirror_spec) & ~(mirror_err > 1e5)
            else:
                wok = np.zeros(ntot, dtype=bool)
            empty = ws_err > 1e5 # (NaN compares False: the NaN of the edges stay NaN)
            # rho_px is saved as -s: the planet side is rho = psfcenter - sep (see PLANET SIDE), so a planet
            # lands at rho_px = +separation, as in the pycrires all-rows files
            rows_blocks.append(np.column_stack((ref_wl, np.where(empty, np.nan, ws_spec), np.where(empty, np.nan, ws_err), wok, np.full(ntot, -s))))
        out_path = '../postavg_spectra_all_rows_bgsub_nomodel.dat'
        pd.DataFrame(np.vstack(rows_blocks)).to_csv(out_path, index=False, header=False, sep=' ', na_rep='nan')
        with open(PLANET_SIDE_MARKER + "_all_rows", 'w') as fh: fh.write(PLANET_SIDE + '\n')
        print(f"Saved {len(rows_blocks)} rows (of {pl_sep_px.size} in the grid) x {ntot} wavelengths to {out_path}")

