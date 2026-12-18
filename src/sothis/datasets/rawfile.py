from dataclasses import dataclass
from pathlib import Path

from astropy.io.fits import Header


@dataclass(slots=True)
class RawFile:
    """
    Represents a single raw FITS file.
    """

    path: Path
    header: Header

    # ---------------------------------------------------------
    # Properties
    # ---------------------------------------------------------

    @property
    def name(self) -> str:
        """File name."""
        return self.path.name
    
    @property
    def is_science(self):
        """
        True if this file corresponds to a science exposure.
        """
    
        return (
            self.dpr_type == "OBJECT"
            and self.target != "OBJECT"
        )
    
    @property
    def is_dark(self):
        """True for dark frames (DPR TYPE = DARK)."""
        return self.dpr_type == "DARK"
    
    @property
    def is_flat(self):
        """True for flat frames (DPR TYPE = FLAT)."""
        return self.dpr_type == "FLAT"

    @property
    def instrument(self):
        """INSTRUME keyword."""
        return self.header.get("INSTRUME")

    @property
    def target(self):
        """OBJECT keyword."""
        return self.header.get("OBJECT")
    
    @property
    def date_obs(self):
        """DATE-OBS keyword."""
        return self.header.get("DATE-OBS")
    
    @property
    def exp_time(self):
        """EXPTIME keyword [s]."""
        return self.header.get("EXPTIME")  
    
    @property
    def dpr_type(self):
        """ESO DPR TYPE keyword (OBJECT, DARK, FLAT, ...)."""
        return self.header.get("ESO DPR TYPE")
    
    @property
    def wave_setting(self):
        """Wavelength setting (ESO INS WLEN ID, e.g. M4368)."""
        return self.header.get("HIERARCH ESO INS WLEN ID")   
    
    @property
    def ndit(self):
        """Number of sub-integrations (ESO DET NDIT)."""
        return self.header.get("HIERARCH ESO DET NDIT")

    @property
    def dit(self):
        """Integration time per sub-integration (ESO DET SEQ1 DIT) [s]."""
        return self.header.get("HIERARCH ESO DET SEQ1 DIT")
    
    @property
    def nod_position(self):
        """Nod position A or B (ESO SEQ NODPOS)."""
        return self.header.get("ESO SEQ NODPOS")    
 
    @property
    def seeing(self):
        """Image-analysis FWHM (ESO TEL IA FWHM) [arcsec]."""
        return self.header.get("HIERARCH ESO TEL IA FWHM")
    
    
    
    
    
    