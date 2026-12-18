"""
Sort CRIRES+ raw files into ESO pipeline folders.
"""

import re
import shutil
from glob import glob
from pathlib import Path

from astropy.io import fits
from tqdm import tqdm


def sort_files(dataset, output):

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    allowed_files = {
        f.path.name
        for f in dataset.files
    }

    xml_files = sorted(glob(str(dataset.path / "*.xml")))

    # Start from an empty raw folder once; every XML adds its frames to it.
    directory = output / "raw"
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)
    copied = 0

    for xml in tqdm(xml_files, desc="XML"):

        with open(xml) as f:
            content = f.read()

        names = re.findall(r'name="(.*)"', content)

        # keep only files surviving validation/fix
        names = [
            dataset.path / f"{name}.fits"
            for name in names
            if f"{name}.fits" in allowed_files
        ]

        if len(names) < 2:
            continue


        wl_set = None

        for name in names:
            header = fits.getheader(name)

            wl_set = header.get(
                "HIERARCH ESO INS WLEN ID"
            )

            if wl_set is not None:
                break


        for name in names:
            target = directory / name.name
            if not target.exists():
                shutil.copyfile(name, target)
                copied += 1

        shutil.copyfile(
            xml,
            directory / Path(xml).name
        )


    if copied == 0:
        raise FileNotFoundError(
            f"No frames listed in the ESO XML files of {dataset.path} survived "
            "validation; nothing to reduce."
        )

    return Path(directory)
    
