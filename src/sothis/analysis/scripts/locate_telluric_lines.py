"""Mask telluric lines in the stellar spectrum of one night.

Run as a script (``sothis analyse`` calls it in the ``tellurics`` step when
``analyse.cut_tellurics`` is true)::

    python locate_telluric_lines.py --folder=<star folder> --obs_folder=<night> \
        --ref_folder=<planet folder> [--cut_treshold=0.8 --show=0]

Reads the molecfit-corrected stellar spectrum of ``<folder>/<obs_folder>``
(copying ``cr2res_obs_nodding_extracted_combined_000.fits`` from the planet
folder if needed), fits an asymmetric-least-squares continuum per chunk, and
blanks every point below ``cut_treshold`` x continuum. Writes
``stellar_spectrum_cleaned.dat`` (wavelength, flux; masked points empty) in
the star folder; the preprocess step uses it to cut the same pixels from the
planet spectra.
"""

##############
### Params ###
##############

STAR_FOLDER = "data/CRIRES/CRIRES_A"
REF_FOLDER = "data/CRIRES/CRIRES_b"
CUT_TRESHOLD = 0.8
SHOW = True
OBS_FOLDER = None # this needs to stay this way


###############
### Imports ###
###############

import os
import sys
import shutil

while not os.path.exists("utils"):
    os.chdir("..")
sys.path.append(os.getcwd())

from utils import *


######################
### Load Arguments ###
######################

# let's see if the parameters above are valid. They don't need to be, but if they are, we can check which observation folder should be processed next
if os.path.isdir(STAR_FOLDER):
    obs_folders = sorted(
        [folder for folder in os.listdir(STAR_FOLDER) if os.path.isdir(os.path.join(STAR_FOLDER, folder))],
        key=lambda x: (x.split("_")[1], x.split("_")[0]) # let's sort them quickly, useless but looks nice
    )
    # let's look inside each obs folder. It has been processed if a .dat file exists in it
    obs_folders_processed = [
        (len([file for file in os.listdir(os.path.join(STAR_FOLDER, obs_folder)) if file.endswith('.dat')]) > 0) # True if in a folder there is a .dat file
        for obs_folder in obs_folders
    ]
    
    if not all(obs_folders_processed):
        for obs_folder, processed in zip(obs_folders, obs_folders_processed):
            if processed:
                Message(f"Observation {cstr(obs_folder):g} already processed!", "#")
            else:
                Message(f"Observation {cstr(obs_folder):y} not processed yet!", "?")
                if OBS_FOLDER is None:
                    OBS_FOLDER = obs_folder
    
    

# now, let's ask what the user wants to do
with FancyArg.create("Cut the telluric lines from the stellar spectrum"):
    FancyArg(
        "folder", default=STAR_FOLDER, type=str, help="Path to the folder that contains the data for the star, Beta Pictoris A"
    )
    FancyArg(
        "obs_folder", type=str, default=OBS_FOLDER, help="Name of the folder correponding to the observation. Should look like this: '202Y-MM-DD_<band>'."
    )
    FancyArg(
        "ref_folder", default=REF_FOLDER, type=str, help="Path to the folder that contain the planetary observations. This folder should also contain the folder <--obs_folder>, juste like <--folder>."
    )
    FancyArg(
        "cut_treshold", type=float, default=CUT_TRESHOLD, help="The treshold (between 0 and 1) to remove the telluric lines. 0.8 means that the lines will be removed if they are below 0.8*baseline."
    )
    FancyArg(
        "show", type=bool, default=SHOW, help="Show the plots during the process."
    )

# get arguments
MAIN_FOLDER, OBS_FOLDER, REF_FOLDER, CUT_TRESHOLD, SHOW = FancyArg.get()

# check arguments
reference_path = os.path.join(REF_FOLDER, OBS_FOLDER)
assert os.path.isdir(reference_path), f"Folder {cstr(reference_path):r} does not exist! Check --ref_folder and --obs_folder arguments."
assert os.path.isdir(MAIN_FOLDER), f"Folder {cstr(star_folder_path):r} does not exist! Check --folder and --obs_folder arguments."
star_folder_path = os.path.join(MAIN_FOLDER, OBS_FOLDER)
if(not os.path.isdir(star_folder_path)):
    star_file = reference_path + '/cr2res_obs_nodding_extracted_combined_000.fits'
    assert os.path.isfile(star_file), f"File {star_file} does not exist! Check --ref_folder and --obs_folder arguments or copy it manually."
    os.makedirs(star_folder_path)
    shutil.copyfile(star_file, star_folder_path + '/cr2res_obs_nodding_extracted_combined.fits')
    Message('File cr2res_obs_nodding_extracted_combined.fits copied in the new folder', '#')

###############################
### Load the reference file ###
###############################

with Task("Loading the reference file"):
    
    # locate the file
    ref_file = [os.path.join(reference_path, file) for file in os.listdir(reference_path) if file.endswith("0.dat")]

    assert len(ref_file) != 0, f"No reference file found in the folder: {cstr(reference_path):r}."
    ref_file = ref_file[0]
    Message(f"Reference file found: {cstr(ref_file):g}", "#")

    # load the file
    ref_spectrum = pd.read_csv(
        ref_file,
        sep=" ",
        header=None,
        names=["wavelength", "flux", "error", "?"],
        usecols=[0,1,2,3]
    )
    ref_spectrum.sort_values(by='wavelength', inplace=True)
    wavelength_basis = ref_spectrum["wavelength"].values


#################################
### Load the stellar spectrum ###
#################################

with Task("Loading the stellar spectrum"):
    
    # locate the file #
    
    fit_files = [
        os.path.join(star_folder_path, file) for file in os.listdir(
            star_folder_path
        ) if file.endswith(".fits")
    ]
    
    assert len(fit_files) == 1, f"Found {len(fit_files)} .fits files in the folder {cstr(star_folder_path):r}!"
    fit_file = fit_files[0]
    Message(f"Stellar spectrum file found: {cstr(fit_file):g}", "#")
    # load the file #
    with Task("Loading the .fits file..."):
        hdul = fits.open(fit_file)
        orders = set(int(key[0:2]) for key in hdul[1].data.dtype.names)
        datasets: list[pd.DataFrame] = []
        for chip in [1, 2, 3]: # the three detectors from CRIRES
            hdu = hdul[chip]

            to_concat = [] # loop over the orders of the chips
            for n in orders:
                try:
                    wl = hdu.data[f'0{n}_01_WL']
                    flux = hdu.data[f'0{n}_01_SPEC']
                    to_concat.append(
                        pd.DataFrame({'wavelength':wl, 'flux':flux}, dtype=np.float64)
                    )
                except KeyError: Message(f"Chip {cstr(chip):r} order {cstr(n):r} not found! Skipping...", "!")

            # merge all the orders of one chip
            datasets.append(pd.concat(to_concat, ignore_index=True))

        # merge all chips
        stellar_df = pd.concat(datasets, ignore_index=True)
        stellar_df.sort_values(by='wavelength', inplace=True)

    # map the file on wavelength basis #
    with Task("Mapping the stellar spectrum on the reference wavelength array", new_line = False):
        stellar_flux = np.interp(
            wavelength_basis, stellar_df['wavelength'].values, stellar_df['flux'].values
        )

        stellar_df = pd.DataFrame({
            "wavelength": wavelength_basis,
            "flux": stellar_flux
        })

stellar_df.dropna(inplace=True)

# split into chunks #

gap_treshold = stellar_df['wavelength'].diff().median() * 1000
mask = stellar_df['wavelength'].diff() > gap_treshold
splits_low = list(
    stellar_df["wavelength"][mask]
)
splits_high = list(
    stellar_df["wavelength"][mask.shift(-1).fillna(False)]
)

intervals = [
    (splits_low[i], splits_high[i+1]) for i in range(len(splits_low)-1)
]
intervals = [(stellar_df['wavelength'].min(), splits_low[0])] + intervals + [(splits_high[-1], stellar_df['wavelength'].max())]

chunks = [
    stellar_df[
        stellar_df['wavelength'].between(low, high, inclusive='left')
    ].copy(deep=True) for low, high in intervals
]

Message(f"{len(chunks)} chunks of data have been identified.")
    

###################################
### Identify the telluric lines ###
###################################

# find the continuum
for chunk in chunks:
    chunk['flux.baseline'], _ = Baseline().asls(
        chunk['flux'].values, lam = 1e12, p = 0.9 # we want absorption lines, we want to be above everyone
    )
    chunk['flux.no_baseline'] = chunk['flux'] - chunk['flux.baseline']

    # remove the deviations of more than 1 std below
    chunk['flux_clean'] = chunk['flux'].copy(deep=True)
    chunk.loc[
        (chunk['flux'] < chunk['flux.baseline'] * CUT_TRESHOLD) |\
            (chunk['flux'] > chunk['flux.baseline'] * (2-CUT_TRESHOLD)),
        'flux_clean'
    ] = None


# merge everything back together
stellar_df = pd.concat(chunks, ignore_index=True)
stellar_df_clean = stellar_df.dropna()[["wavelength","flux"]]

data_loss_as_str = f"{1 - len(stellar_df_clean)/len(stellar_df):.0%}"
Message(f"Lost {cstr(data_loss_as_str):y} of the data","?")


# plot the stellar spectrum #
if SHOW:
    plt.figure(figsize=(12, 6))
    plt.title(f"Stellar spectrum ({1 - len(stellar_df_clean)/len(stellar_df):.0%} dropped)")
    
    for i, chunk in enumerate(chunks):
        
        if i==0: # add the legend only once
            plt.plot(chunk['wavelength'], chunk['flux'], color="red", linewidth=0.3,label='Telluric lines')
            plt.plot(chunk['wavelength'], chunk['flux.baseline'], color="black", linewidth=1, label='Baseline')
            
            # plot what will not be removed, that is where flux clean is not set to None
            chunk_clean = chunk[chunk['flux_clean'].notna()]
            plt.plot(
                chunk_clean['wavelength'], chunk_clean['flux'], color="blue", linewidth=0.3, label = 'Cleaned flux'
            )
        else:
            plt.plot(chunk['wavelength'], chunk['flux'], color="red", linewidth=0.3)
            plt.plot(chunk['wavelength'], chunk['flux.baseline'], color="black", linewidth=1)
            
            # plot what will not be removed, that is where flux clean is not set to None
            chunk_clean = chunk[chunk['flux_clean'].notna()]
            plt.plot(
                chunk_clean['wavelength'], chunk_clean['flux'], color="blue", linewidth=0.3
            )
    
    plt.xlabel("Wavelength [nm]")
    plt.ylabel("Flux [contrast]")
    plt.ylim(bottom=0)
    plt.legend()
    plt.show()
    
    
####################### 
### Save the result ###
#######################

output_file = os.path.join(star_folder_path, "stellar_spectrum_cleaned.dat")
with Task(f"Saving the result to {cstr(output_file):b}", new_line=False):
    stellar_df_clean.to_csv(output_file, sep=" ", index=False, header=False)


