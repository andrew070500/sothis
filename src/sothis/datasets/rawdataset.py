from __future__ import annotations

from pathlib import Path
from astropy.io import fits

from .rawfile import RawFile
from sothis.adapters.adapter import Adapter

import numpy as np

class RawDataset:
    """
    Represents a raw observing dataset.

    A RawDataset corresponds to a directory containing the original FITS
    files downloaded from the ESO archive. The class is intentionally
    instrument-agnostic: it does not attempt to classify files or perform
    any reduction itself.

    Parameters
    ----------
    path : str or Path
        Path to the directory containing the raw FITS files.
    """

    def __init__(self, path: str | Path):

        self.path = Path(path).expanduser().resolve()

        if not self.path.exists():
            raise FileNotFoundError(self.path)

        if not self.path.is_dir():
            raise NotADirectoryError(self.path)


        self.files = self._scan_files()   
        
        self.adapter = None

    def __repr__(self):

        return (
            f"RawDataset("
            f"path='{self.path}', "
            f"name= {self.name}, "
            f"nfiles={len(self.files)})"
        )

    def __len__(self):

        return len(self.files)
    
    # ---------------------------------------------------------
    # Properties 
    # ---------------------------------------------------------
    
    @property
    def instrument(self):
        """The instrument, if all files agree; else None."""
        instruments = {
            file.instrument
            for file in self.files
            if file.instrument is not None
        }
    
        if len(instruments) == 1:
            return instruments.pop()
    
        return None
    
    @property
    def setting(self):
        """Wavelength setting of the science frames (a set if they differ)."""
        science = [
            f for f in self.files
            if f.is_science
        ]
    
        return self._unique(
            f.wave_setting
            for f in science
        )
    
    @property
    def exp_time(self):
        """Exposure time of the science frames (a set if they differ)."""
        science = [
            f for f in self.files
            if f.is_science
        ]
    
        return self._unique(
            f.exp_time
            for f in science
        )
    
    @property
    def target(self):
        """Target of the science frames (a set if they differ)."""
        science = [
            f for f in self.files
            if f.is_science
        ]
    
        return self._unique(
            f.target
            for f in science
        )
    
    @property
    def name(self):
        """Folder name ``<date>_<setting>`` from the science frames' DATE-OBS dates."""
        science = [
            f for f in self.files
            if f.is_science
        ]
        
        dates = sorted({
            f.date_obs.split("T")[0]
            for f in science
            if f.date_obs
        })
        date = dates[0] if dates else None  # UT date of the first science frame

        setting = self.setting
        if isinstance(setting, set):
            setting = "+".join(sorted(setting)) or None

        return '_'.join([str(date), str(setting)])
    
    @property
    def seeing(self):
        """Mean seeing of the science frames [arcsec]; None if no frame has it."""
        seeing = [
            float(f.seeing) for f in self.files
            if f.is_science and f.seeing is not None
        ]

        return sum(seeing) / len(seeing) if seeing else None
        

    # ---------------------------------------------------------
    # Private methods
    # ---------------------------------------------------------

    def _scan_files(self):
        """
        Scan the dataset directory and create RawFile objects.
        """
    
        files = []
    
        for path in sorted(self.path.glob("*.fits")):
    
            try:
                header = fits.getheader(path)
    
                files.append(
                    RawFile(
                        path=path,
                        header=header,
                    )
                )
    
            except Exception:
                continue
    
        if len(files) == 0:
            raise ValueError(f"No readable FITS files found in '{self.path}'.")
    
        return files

    
    def __iter__(self):
        return iter(self.files)

    
    def _unique(self, values):
        """The single non-None value in ``values``, or the set of values if there are several."""
        values = {v for v in values if v is not None}
    
        if len(values) == 1:
            return values.pop()
    
        return values
    
    def _require_adapter(self):
        """
        Return the configured adapter.
    
        Raises
        ------
        RuntimeError
            If no adapter has been configured.
        """
    
        if self.adapter is None:
            raise RuntimeError(
                "No adapter configured. "
                "Call dataset.set_adapter(...) first."
            )
    
        return self.adapter
    
    
    def info(self):
        """
        Print a summary of the dataset.
        """
        
        print("Raw Dataset")
        print("----------------------------------------")
        print()
        print(f"Path           : {self.path}")
        print(f"FITS files     : {len(self.files)}")
        print()
        print("----------------------------------------")
        print()
        print("SCIENCE data")
        print()
        print(f"Instrument     : {self.instrument}")
        print(f"Target         : {self.target}")
        print(f"Setting        : {self.setting}")
        print(f"Exposure time  : {self.exp_time}")
        print(f"Average seeing : {self.seeing}")
        print()
        print("----------------------------------------")
        print()
        
        from collections import Counter
        
        counts = Counter(
            file.dpr_type
            for file in self.files
        )
        print("Frame types")
        print()
        for key, value in counts.items():
            if key is not None: 
                print(f"{key:<25}: {value}")
        print()
        print("----------------------------------------")

            
    def plot(self, kind='OBJECT', index=1):
        """
        Plot one FITS image.
        """

        import matplotlib.pyplot as plt
        
        aliases = {
            "science": "OBJECT",
            "flat": "FLAT",
            "dark": "DARK",
            "wave": "WAVE,ABSORPTION_N2O",
            "metrology": "LAMP,METROLOGY",
        }
        
        if kind in aliases.keys():
            kind = aliases[kind]
        
        selected = [
            file
            for file in self.files
            if file.dpr_type == kind
        ]

        with fits.open(selected[index].path) as hdul:
        
            image_extensions = [
                i for i, hdu in enumerate(hdul)
                if hdu.data is not None
            ]
            
            fig, axes = plt.subplots(1, len(image_extensions), figsize=(15,5), sharey=True)
            axes = np.atleast_1d(axes)

            for ax, extension in zip(axes, image_extensions):
        
                ax.imshow(
                    hdul[extension].data,
                    origin="lower",
                    aspect="auto"
                )
                ax.set_title(f"Detector {extension}")

        fig.suptitle(self.files[index].name)        
        plt.show()
        
    
    def set_adapter(self, adapter: Adapter):
        """
        Attach a reduction adapter to the dataset.
        """
            
        if not isinstance(adapter, Adapter):
            raise TypeError(
                f"{adapter!r} is not an Adapter."
            )
    
        self.adapter = adapter
    
        return self

    
    def validate(self, adapter=None):
        """
        Validate the dataset against a reduction adapter.
        """
    
        adapter = self._require_adapter()
    
        return adapter.validate(self)
    
    
    def fix(self, adapter=None, **kwargs):
        """
        Return a corrected copy of the dataset.
        """
    
        adapter = self._require_adapter()
    
        return adapter.fix(self, **kwargs)
        
        
    def reduce(self, adapter=None, **kwargs):
        """
        Delegate reduction to an adapter.
        """
        
        adapter = self._require_adapter()
    
        return adapter.reduce(self, **kwargs)
    
    
    def help(self, adapter=None, **kwargs):
        """Print the adapter's help on preparing and reducing this dataset."""
        adapter = self._require_adapter()
    
        return adapter.help(self, **kwargs)