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

    xml_files = glob(str(dataset.path / "*.xml"))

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


        directory = (
            output /
            "raw"
        )
        
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


        for name in names:
            shutil.copyfile(
                name,
                directory / name.name
            )

        shutil.copyfile(
            xml,
            directory / Path(xml).name
        )


    return Path(directory)
    
