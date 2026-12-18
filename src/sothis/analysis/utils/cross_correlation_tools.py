"""Doppler-shifted cross-correlation of a spectrum with a model (``cross_correlate``) and its masks."""

if __name__ == "__main__":
    import os
    import sys
    while not os.path.exists('utils'):
        os.chdir('..')
    print("Current working directory:", os.getcwd())
    sys.path.append(os.getcwd())


import pandas as pd

import numpy as np
import matplotlib.pyplot as plt

from astropy import units as u
from astropy import constants as const

from utils.fancy_print import Message, Task, FancyIterator as FancyIter

c = const.c.to(u.km/u.s).value


def cross_correlate(s1:pd.DataFrame, s2:pd.DataFrame, velocities:np.ndarray, weight:np.ndarray = None, mask:np.ndarray = None, x_axis:list[str] = ["wavelength","wavelength"], y_axis:list[str]=["flux", "flux"], center:bool=False)->np.ndarray:
    """
    Compute cross-crrelation coefficients between two spectras. s1 should be the smallest dataset, since what is computed will be:
    >>> s1.corr(s2.mapped_on(s1))
    This is done this way, since we usually cross correlate spectrum to model, with the model covering a wider range of wavelengths.

    Paramters
    ---------
    s1 (pd.DataFrame): DataFrame representing the first spectrum dataset. Smallest df. Wavelength assumed to be in nm.
    s2 (pd.DataFrame): DataFrame representing the second spectrum dataset. Largest df. Wavelength assumed to be in nm.
    velocities (np.ndarray & units.Quantities): the velocities to compute the cross-correlation on. Assumed to be in km/s.
    weight: (np.ndarray, optional): the weight to apply on the first dataset. Defaults as None.
    mask: (np.ndarray, optional): the mask to apply on the first dataset. Defaults as None (mask will be set to True only values). Allows to remove some part of the data for the computation of the CCF.
    x_axis (list[str],optional): the column names of the x-axis in df1 and df2. This will be the x-axis of the interpolation. Defaults as "wavelength".
    y_axis (list[str],optional): the column names of the y-axis in df1 and df2. This will be the y-axis of the interpolation. Defaults as "flux"

    If x_axis or y_axis are string, they will be converted into a list, eg. x_axis = [x_axis,x_axis]

    Returns
    -------
    np.ndarray: the cross-correlation coefficients. Same shape as velocities
    """

    assert np.all(np.diff(s1[x_axis[0]]) > 0) and\
        np.all(np.diff(s2[x_axis[1]]) > 0), "The x-axis must be monotonic in order to perform cross-correlation"

    if type(x_axis)==str:
        x_axis = [x_axis,x_axis]
    if type(y_axis)==str:
        y_axis = [y_axis,y_axis]

    if mask is None:
        mask = np.ones(len(s1),dtype=bool)

    if weight is None:
        weight = np.ones(len(s1))

    # doppler shift will change the wavelength values, wich might raise an error when mapping the two datasets.
    # Thus, the smallest dataset must be made small enough to fit in the largest dataset, even when shifted by the velocity.


    MARGIN = velocities.max()/c * s2[x_axis[1]].max() # nm # maximal shift due to doppler effect
    MARGIN = np.round(MARGIN) + 1

    if not (
        (s1[x_axis[0]].min() >= s2[x_axis[1]].min() + MARGIN) and (s1[x_axis[0]].max() <= s2[x_axis[1]].max() - MARGIN)
    ):
        Message("The x-axis of the first spectrum must be stricly included in the x-axis of the second spectrum (necessary for interpolation) (with a margin of 5nm, since velocity shift moves the wavelengths)", "!")
        Message("You can try by switching the two spectra, or applying a mask on the first one to reduce wavelength range","!")
        Message(f"Example: df1 = df1[df1.between(df2['wl'].min() + {MARGIN:.0f} ,df2['wl'].max()) - {MARGIN:.0f}]","!")
        Message("First spectrum is clipped","?")

        clipping_mask = s1[x_axis[0]].between(
            s2[x_axis[1]].min() + MARGIN,
            s2[x_axis[1]].max() - MARGIN
        )
        s1 = s1[
            clipping_mask
        ]
        mask = mask[clipping_mask.values]
        weight = weight[clipping_mask.values]

    # now we can compute the cross correlation
    # for each velocity, we apply velocity shift on one of the two datasets
    # then we map the shifted dataset on the other one
    # finally we compute the correlation coefficient

    out = []

    for v in FancyIter(velocities):

        # doppler shift
        s1_shifted = s1.copy()
        s1_shifted[x_axis[0]] = s1[x_axis[0]] * (1 + v / c)**-1

        # map the second array on the new shifted wavelengths
        # we do this this way because s1 (probably corresponds to the model, covering arbitrary range of wavelengths)
        # is bigger than s2 (the mesured data, covering a smaller range of wavelengths)
        s1_shifted["s2_interpolated"] = np.interp(
            s1_shifted[x_axis[0]],
            s2[x_axis[1]],
            s2[y_axis[1]]
        )
        s1_shifted[y_axis[0]] *= weight
        s1_shifted = s1_shifted[mask] # remove parts we don't want to take into account
        out.append(s1_shifted[y_axis[0]].corr(s1_shifted["s2_interpolated"]))

    out = np.array(out)
    if center:
        out = out - out.mean()

    return out


def ccf_mask(flux: pd.Series, tolerance:float = 1e-6, n_shifts:int = 3) -> np.ndarray:
    """
    A spectrum might contain a range of data points that correspond to removed data that has been interpolated.
    This data depends only on the 2 closest datapoints outside of the part that has been removed. Therefore, these datapoints
    should not be taken into account when computing the cross-correlation function. This function returns a mask that can be
    passed as argument to the cross_correlate function. The part to remove is computed by taking the derivative of the spectrum,
    and looking for consecutive points with the same slope value. These correspond to interpolated points.

    In other terms, we look at when the second derivative is null. And it must be the case over a certain number of data points, since 
    some interpolation might happen between two original data points.

    Parameters
    ----------
    flux (pd.Series): the flux values of the spectrum. These will be used to locate the interpolated data points.
    tolerance (float, optional): the tolerance to consider that two values are equal. Defaults as 1e-8. Will be multiplied by the std of the flux.
    n_shifts (int, optional): the number of shifts to apply to the mask to remove interpolated points. Defaults as 3. This means that in order to be removed, a datapoint must have his 3 left neighbours or 3 right neighbours also having a second derivative of 0.
    """
    assert isinstance(flux, pd.Series), f"flux must be a pandas Series, not {flux.__class__.__name__}!"

    mask = (
        (
            flux.diff().shift(-1, fill_value=0) # first derivative
        ).diff().abs() < tolerance * flux.diff().std() # absolute value of second derivative
    ) # mask corresponds to data to remove

    mask_left = mask.copy(deep=True) # avoid modifying the original mask
    mask_right = mask.copy(deep=True)
    mask_center = mask.copy(deep=True)
    # now we want to make sure that we are not removing one single point, but rather a range of points. So we shift the mask left and right, and if we still find interpolated points,
    # then this means that we need to remove them indeed.
    for i in range(1,n_shifts+1):
        mask_left &= mask.copy(deep=True).shift(i, fill_value=False) # remove if neighbours also must be removed
        mask_right &= mask.copy(deep=True).shift(-i, fill_value=False)

    for i in range(1, (n_shifts+1)//2+1):
        mask_center &= mask.copy(deep=True).shift(i, fill_value=False) & mask.copy(deep=True).shift(-i, fill_value=False)

    mask = (mask_left | mask_right | mask_center) # remove if it is the case in one direction
    return ~mask # we want to keep the data that is not interpolated




def plot_ccf(
    velocities:np.ndarray, ccf:np.ndarray, ccf_anti:np.ndarray = None, wavelength:float = None,
    title:str = "Cross Correlation Function", ccf_label:str="CCF of the planet-spectrum", ccf_anti_label="CCF of the spectrum on the opposite side",
    figsize:tuple = None, dpi:int = None
)->None:
    """
    Plot the cross-correlation function of the dataset.

    Parameters
    ----------
    velocities (np.ndarray): the velocities at which the cross-correlation was computed
    ccf (np.ndarray): the cross-correlation coefficients
    ccf_anti (np.ndarray, optional): the anti-cross-correlation coefficients. Defaults as None
    wavelength (float, optional): the wavelength values to plot on the x-axis, alongside the velocities. Defaults as None. If Dataframe, or Series, median of 'wavelength' column is used.
    smooth_window (int, optional): the window to use for smoothing the CCF (as index). If -1, no smoothing is applied. Defaults as -1.
    subtract_anti_ccf (bool, optional): if True, a fitted anti-CCF will be subtracted from the CCF. Defaults as False.
    """

    if wavelength is not None:
        if type(wavelength) == pd.DataFrame:
            wavelength = wavelength["wavelength"]
        if type(wavelength) == pd.Series:
            wavelength = wavelength.median()


    if figsize is not None:
        if dpi is not None:
            plt.figure(figsize=(10, 5) ,dpi = dpi)
        else:
            plt.figure(figsize=figsize)
    else:
        if dpi is not None:
            plt.figure(dpi = dpi)
        else:
            plt.figure()

    ax = plt.subplot(1,1,1)
    ax.axhline(0, color='black', linestyle="--", zorder = 100)

    # renormalize ccf on ccf_anti standard deviation
    if ccf_anti is not None:
        ccf = ccf / ccf_anti.std()
        ccf_anti = ccf_anti / ccf_anti.std()
    else:
        mask_away_from_peak = (velocities > np.quantile(velocities,0.75)) | (velocities < np.quantile(velocities,0.25))
        ccf = (ccf - ccf.mean()) / ccf[mask_away_from_peak].std()

    # plot ccf
    ax.plot(velocities, ccf, color="darkblue", label=ccf_label, zorder=0)

    # plot ccf_anti
    if ccf_anti is not None:
        ax.plot(velocities, ccf_anti, color="grey", label=ccf_anti_label, zorder = - 2, linestyle='--')

    # show maximum #
    max_index = np.argmax(ccf)
    ax.axvline(velocities[max_index], color="red", linestyle="--", label=f"{velocities[max_index]:.0f} km/s", zorder = 99)

    ax.set_title(title)
    ax.set_xlabel(r'Velocity lag [$ \rm km \cdot s^{-1} $]')

    if ccf_anti is not None:
        ax.set_ylabel('Cross-correlation [std(opposite-ccf)]')
    else:
        ax.set_ylabel('Cross-correlation [deviation]')
    ax.legend()

    # upper axis
    if wavelength is not None:
        ax_up = ax.twiny()
        ax_up.set_xlim(ax.get_xlim())
        ax_up.set_xticks(ax.get_xticks(), labels = [f'{(wavelength * v/c):.1f}' for v in ax.get_xticks()])
        ax_up.set_xlabel("Wavelength lag [nm]")

    plt.tight_layout()
    plt.show()


#########################
### Utility functions ###
######################### # for wl_by_wl ccf

def weighted_mean(data_points: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean of ``data_points``."""
    return np.sum(data_points * weights) / np.sum(weights)

def weighted_covariance(data_points: np.ndarray, model_points:np.ndarray, weights: np.ndarray) -> float:
    """Weighted covariance of data and model with the same weights."""
    return np.sum(weights * (data_points - weighted_mean(data_points, weights)) * (model_points - weighted_mean(model_points, weights))) / np.sum(weights)

def weighted_correlation(data_points: np.ndarray, model_points:np.ndarray, weights: np.ndarray) -> float:
    """Weighted Pearson correlation coefficient between data and model."""
    cov_xy = weighted_covariance(data_points, model_points, weights)
    cov_xx = weighted_covariance(data_points, data_points, weights)
    cov_yy = weighted_covariance(model_points, model_points, weights)
    return cov_xy / np.sqrt(cov_xx * cov_yy)



if __name__ == "__main__":
    np.random.seed(42)

    with Task("Testing cross_correlation_tools.py"):
        # initializing testing data
        with Task("Initializing testing data", new_line=False):

            # generating random emission lines
            wavelengths = np.arange(2800,4800,1e-2)
            lines = np.random.choice(wavelengths,len(wavelengths)//1000)
            heights = np.random.uniform(0,1, len(lines))
            heights[lines<np.median(wavelengths)] *= -1 # model absorption lines rather than emission lines

            model = sum([np.exp(-((wavelengths - line)**2)/(2*0.1**2)) * height for line,height in zip(lines,heights)]) # takes already 5s
            noise = np.random.normal(0,np.mean(np.abs(heights)),len(wavelengths))
            bad_baseline = 0.1*((wavelengths * 1e-3) - 3)**2 + 0.1 * ((wavelengths *1e-3) - 4.5)**3
            flux = model + noise * 10

            # creating the dataframes
            df = pd.DataFrame({
                "wavelength": wavelengths,
                "flux": flux,
                "flux_anti": flux - model
            })
            df_model = pd.DataFrame({
                "wavelength": wavelengths,
                "flux": model + bad_baseline
            })
            df_model["flux"] -= df_model["flux"].mean()

            # mesured data covers usually a more restricted range of wavelengths
            df = df[
                df["wavelength"].between(3000,4500)
            ]

        with Task("Loosing some data", new_line=True):

            # let's loose some data and loose the information where the data is lost
            df.loc[df["wavelength"].between(3500, 3700), "flux"] = None
            Message(f"{(df['flux'].isna()).sum()} data points have been removed")
            df["flux"] = np.interp(df["wavelength"], df.dropna()["wavelength"], df.dropna()["flux"])

        with Task("Finding the lost data", new_line=False):
            # let's find it back
            mask = ccf_mask(df['flux'], n_shifts=3)

        print("Masked datapoints:", (~mask).sum())


        plt.title("Model and data comparison")
        plt.scatter(df['wavelength'], df['flux'], label='Data', s=0.1, color='black')
        plt.plot(df_model['wavelength'], df_model['flux'], label='Model', color='orange')
        plt.xlabel("Wavelength [nm]")
        plt.ylabel("Flux [cgs]")

        ybottom, ytop = plt.ylim()

        plt.fill_between(
            df['wavelength'],
            ytop,
            ybottom,
            where=~mask,
            facecolor='red',
            zorder=-10,
            alpha = 0.3,
            label = "Discarded data"
        )


        plt.legend()
        plt.show()

        with Task("Applying Doppler Shift of 30km/s", new_line=False):
            df['wavelength'] = df['wavelength'].apply(lambda x: x * (1 + 30/c))

        # testing cross correlate
        with Task("Computing cross correlations"):
            velocities = np.linspace(-300,300,601)
            ccf = cross_correlate(
                df,
                df_model,
                velocities,
                center=True
            )
            ccf_anti = cross_correlate(
                df,
                df_model,
                velocities,
                y_axis = ["flux_anti","flux"],
                center=True
            )

        Message(f"The cross-correlation peak should appear at {'30 km/s'}", "?")

        # showing the result
        plot_ccf(
            velocities,
            ccf,
            ccf_anti,
            df,
            ccf_label="CCF between model and noisy data",
            ccf_anti_label="CCF between model and pure noise",
            figsize=(15, 5)
        )



