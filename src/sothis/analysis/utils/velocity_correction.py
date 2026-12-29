"""Radial velocities for a planet on a given date (``Velocity.get``): barycentric,
systemic and planet orbital velocity. The orbit comes from ``sothis.orbit`` (config or
data/orbits.yaml); only for planets not listed there from the NASA Exoplanet Archive via petitRADTRANS.
"""
if __name__ == "__main__":
    import os
    import sys
    while not os.path.exists('utils'):
        os.chdir('..')
    print(os.getcwd())
    sys.path.append(os.getcwd())


import logging
import os
import warnings

from astropy import units as u
from astropy import constants as const
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation

import pandas as pd
import numpy as np

from utils import Task, Message, cstr
from petitRADTRANS.planet import Planet
from petitRADTRANS.physical_constants import r_jup
from sothis import orbit as known_orbits
from sothis.systemic import ENV, systemic_velocity

log = logging.getLogger("sothis")
_warned = set()  # planets already warned about


# Planet data come from petitRADTRANS (NASA Exoplanet Archive).
# Reminder: the data is in CGS units and in degrees for angles and in Julian days for time.


class Velocity:
    """
    Allows to easiely collect the planet data, and then calculate to different contribution to the radial velocity of the system.

    Methods
    -------
    - get(date:str) -> dict : returns the radial velocity of the system at the given date

    Example
    -------
    >>> Velocity.get('b',"2021-11-11)
    {
        "vrad_earth": ..., # Earth's barycentric velocity (to be subtracted)
        "vrad_betapic": ..., # system velocity
        "vrad_planet": ..., # planet's radial velocity
        "vrad_planet_amplitude": ..., # amplitude of the planet's radial velocity (K factor, time independant) (not necessary, only provides information on the separation between the planet and the star)
        "vrad_tot": ..., # overall correction (vrad_betapic + vrad_planet - vrad_earth) (convention is the one of the Doppler effect)
    }
    """


    last_params = None

    def __init__(self,planet:str):
        """Load the orbital parameters of ``planet`` (NASA Exoplanet Archive name, e.g. "bet Pic b") from petitRADTRANS."""
        try:
            prt_planet = Planet.get(planet)
        except Exception as exc:
            raise ValueError(
                f"Could not load planet {planet!r} with "
                "petitRADTRANS Planet.get(). Check the catalogue name."
            ) from exc

        self.prt_planet = prt_planet
        self.planet_char = planet
        self.planet = {
            "name": prt_planet.name,
            "orbital_period":(prt_planet.orbital_period * u.s).to(u.year),
            "semi_major_axis":(prt_planet.orbit_semi_major_axis * u.cm).to(u.au), # a
            "excentricity": prt_planet.orbital_eccentricity, # number e (0 for circle, 1 for parabola)
            "inclination": prt_planet.orbital_inclination * u.deg, # angle i
            "epoch_of_periastron": (prt_planet.epoch_of_periastron * u.s).to(u.day), # t0
            "argument_of_periastron": prt_planet.argument_of_periastron * u.deg, # angle ω ?
            "ra": prt_planet.ra * u.deg, # skycoord
            "dec": prt_planet.dec * u.deg, # skycoord
            "planet_mass": (prt_planet.mass * u.g).to(u.M_jup),
            "star_mass": (prt_planet.star_mass * u.g).to(u.M_sun),
            "observation_loc": EarthLocation.of_site('Paranal')
        }

        self._use_known_orbit()
        self._validate_parameters()
        self.planet["star_rv"] = self._get_star_rv()

        Velocity.last_params = {key:val for key,val in self.planet.items()}


    def _use_known_orbit(self):
        """Replace the archive's orbit by the one of the config or of SOTHIS; warn if there is none."""
        orbit = known_orbits.find(self.planet_char, os.environ.get(known_orbits.ENV))
        if orbit is None:
            if self.planet_char not in _warned:
                _warned.add(self.planet_char)
                log.warning(
                    "%s: orbit from the NASA Exoplanet Archive (argument of periastron %.0f degrees), which does not say if "
                    "that angle is the planet's or the star's. If it is the star's, the planet's velocity has the wrong "
                    "sign. Give the orbit of one paper in 'target: orbits:' to be sure",
                    self.planet_char, self.planet["argument_of_periastron"].value)
            return
        self.planet.update({
            "orbital_period": (orbit["period"] * u.day).to(u.year),
            "excentricity": orbit["eccentricity"],
            "inclination": orbit["inclination"] * u.deg,
            "epoch_of_periastron": orbit["periastron_time"] * u.day,
            "argument_of_periastron": orbit["argument_of_periastron"] * u.deg,
            "planet_mass": orbit["planet_mass"] * u.M_jup,
            "star_mass": orbit["star_mass"] * u.M_sun,
        })


    def _validate_parameters(self):
        """Check that the orbital parameters needed for the velocity calculation are present and physical."""
        required_positive = {
            "orbital_period": self.planet["orbital_period"],
            "star_mass": self.planet["star_mass"],
            "planet_mass": self.planet["planet_mass"],
        }

        missing = []

        for name, value in required_positive.items():
            if not np.all(np.isfinite(value.value)) or np.any(value.value <= 0):
                missing.append(name)

        required_finite = {
            "excentricity": self.planet["excentricity"],
            "inclination": self.planet["inclination"],
            "epoch_of_periastron": self.planet["epoch_of_periastron"],
            "argument_of_periastron": self.planet["argument_of_periastron"],
            "ra": self.planet["ra"],
            "dec": self.planet["dec"],
        }

        for name, value in required_finite.items():
            numeric_value = (
                value.value if hasattr(value, "value") else value
            )

            if not np.all(np.isfinite(numeric_value)):
                missing.append(name)

        eccentricity = self.planet["excentricity"]

        if np.isfinite(eccentricity) and not 0 <= eccentricity < 1:
            raise ValueError(
                f"{self.planet_char!r} has invalid eccentricity "
                f"e={eccentricity}; expected 0 <= e < 1."
            )

        if missing:
            raise ValueError(
                f"Cannot calculate the orbital radial velocity for "
                f"{self.planet_char!r}. Missing or invalid parameters: "
                f"{', '.join(missing)}"
            )


    def _get_star_rv(self):
        """Systemic radial velocity of the host star: the setting ``target: systemic_velocity``, or 20.5 km/s for beta Pic."""
        return systemic_velocity(self.planet_char, os.environ.get(ENV)) * u.km / u.s


    def get_dict(self,date:str) -> dict:
        """
        Args
        ----
        - date (str): date of the observation (eg. "2022-11-29" or "2022-11-29T12:00:00")

        Returns
        -------
        dict: dictionnary with the following keys:
            - "vrad_earth" : Earth's barycentric velocity (= + v_corr the velocity given by astropy)
            - "vrad_betapic" : Beta Pictoris' barycentric velocity
            - "vrad_planet" : Beta Pictoris b's or c's radial velocity
            - "vrad_planet_amplitude" : K factor (amplitude of the planet's radial velocity)
            - "vrad_tot" : Total radial velocity of the system (vrad_betapic + vrad_planet - vrad_earth)

        All in km/s
        """
        return Velocity.radial_velocity(date,self.planet)


    @staticmethod
    def radial_velocity(date:str, planet:dict) -> dict:
        """
        Parameters
        ----------
        date:str : date of the observation (eg. "2022-11-29" or "2022-11-29T12:00:00")
        planet:Literal['b','c'] : planet to observe

        Returns
        -------
        dict : dictionnary with the following keys:
            - "vrad_earth" : Earth's barycentric velocity (= + v_corr the velocity given by astropy)
            - "vrad_betapic" : Beta Pictoris' barycentric velocity
            - "vrad_planet" : Beta Pictoris b's or c's radial velocity
            - "vrad_tot" : Total radial velocity of the system (vrad_betapic + vrad_planet - vrad_earth)

        All in km/s
        """
        planet = {key:val for key,val in planet.items()} # copy the dictionary
        planet['date'] = Time(date)
        # barrycentric-correction
        sc = SkyCoord(ra=planet["ra"], dec=planet["dec"])
        vrad_earth = sc.radial_velocity_correction(obstime=planet['date'], location=planet['observation_loc'])
        # relative systeme velocity
        vrad_betapic = planet["star_rv"]

        # velocity of the planet
        vrad_planet = Velocity.rv(planet)

        return {
            "vrad_earth":vrad_earth.to(u.km/u.s).value,
            "vrad_betapic":vrad_betapic.to(u.km/u.s).value,
            "vrad_planet":vrad_planet.to(u.km/u.s).value,
            "vrad_planet_amplitude": abs(Velocity.rv_amplitude(planet).to(u.km/u.s).value),
            "vrad_tot": (- vrad_earth + vrad_betapic + vrad_planet).to(u.km/u.s).value
        }


    ########################
    ### ORBITAL GEOMETRY ###
    ########################
    @staticmethod
    def mean_anomaly(planet:dict) -> float:
        """
        Returns the mean anomaly of the planet at the given date (rad)
        """
        with warnings.catch_warnings():
            # the periastron can be years ahead, where leap seconds are not known yet ("dubious year"): a few seconds at most
            warnings.filterwarnings("ignore", message=".*dubious year")
            periastron = Time(planet['epoch_of_periastron'], format='jd').tai
        mean_anomaly = (2 * np.pi * u.rad) * (planet["date"] - periastron) / planet["orbital_period"]
        mean_anomaly%=2*np.pi*u.rad
        return mean_anomaly
    
    @staticmethod
    def eccentric_anomaly(planet:dict) -> float:
        """
        Returns the eccentric anomaly of the planet at the given date (rad). Uses the mean anomaly to compute it.
        """
        mean_anomaly = Velocity.mean_anomaly(planet)
        E = 0 * u.rad
        tolerance = 1e-8 * u.rad
        for i in range(1000):
            old_E = E
            E = mean_anomaly + planet["excentricity"] * np.sin(old_E) * u.rad
            if abs(E - old_E) < tolerance:
                return E
        raise ValueError("Could not compute the eccentric anomaly, for some reason")

    @staticmethod
    def true_anomaly(planet:dict) -> float:
        """
        Returns the true anomaly of the planet at the given date (rad). Uses the eccentric anomaly to compute it.
        """
        eccentric_anomaly = Velocity.eccentric_anomaly(planet)
        return 2 * np.arctan(
            np.sqrt((1 + planet["excentricity"])/(1 - planet["excentricity"]))\
                * np.tan(eccentric_anomaly.to(u.rad) / 2)
        )
    
    @staticmethod
    def rv_amplitude(planet:dict) -> float:
        """
        Returns the radial velocity amplitude of the planet (km/s)
        """
        K_pl = 28.4329 * (u.m / u.s)\
            * (1-planet["excentricity"]**2)**(-0.5)\
                * (planet["star_mass"] * np.sin(planet["inclination"])) / u.Mjup\
                    * ((planet["star_mass"] + planet["planet_mass"]) / u.Msun) ** (-2/3)\
                        * (planet["orbital_period"] / u.year) **(-1/3)
        K_pl = K_pl.to(u.km/u.s)
        # Note: this is the stellar RV-amplitude formula; the planet moves in the
        # opposite direction, but the sign is not flipped here.
        
        return K_pl
    
    @staticmethod
    def rv(planet:dict) -> float:
        """
        Returns the radial velocity of the planet at the given date (km/s)
        """
        K_pl = Velocity.rv_amplitude(planet)
        true_anomaly = Velocity.true_anomaly(planet)
        return K_pl * (
            np.cos(planet["argument_of_periastron"] + true_anomaly) + planet["excentricity"] * np.cos(planet["argument_of_periastron"]) # the time dependence is already in the mean anomaly
        )

    @staticmethod
    def get(planet:str,date:str) -> dict:
        """
        Args
        ----
        - planet (Literal['b','c']): planet to observe in Beta Pictoris' system
        - date (str): date of the observation (eg. "2022-11-29" or "2022-11-29T12:00:00")

        Returns
        -------
        dict: dictionnary with the following keys:
            - "vrad_earth" : Earth's barycentric velocity (= + v_corr the velocity given by astropy)
            - "vrad_betapic" : Beta Pictoris' barycentric velocity
            - "vrad_planet" : Beta Pictoris b's or c's radial velocity
            - "vrad_planet_amplitude" : K factor (amplitude of the planet's radial velocity)
            - "vrad_tot" : Total radial velocity of the system (vrad_betapic + vrad_planet - vrad_earth)

        All in km/s.

        Example
        -------
        >>> rv_tot = Velocity.get('b','2021-11-11') # positive if the planets gets away from the earth
        # brings back the mesured data to planet rest frame
        >>> data['wavelength'] = data['wavelength'] * (1 + rv_tot / c) ** -1
        # put the model to the same velocity as the planet
        >>> model['wavelength'] = model['wavelength'] * (1 + rv_tot / c)
        """
        return Velocity(planet).get_dict(date)


if __name__ == "__main__":

    # Landman et al. (2023) => 11.9 +- 0.8 km/s on 11-11-2021
    velocity = Velocity.get('bet Pic d','2026-02-15')

    velocity_barry_frame = velocity["vrad_betapic"] + velocity["vrad_planet"]
    velocity_barry_frame_as_str = f"{velocity_barry_frame:.1f}"

    velocity_planet = velocity["vrad_planet"]
    velocity_planet_as_str = f"{velocity_planet:.1f}"

    vrad_earth = velocity["vrad_earth"]
    Message(f"Barycentric velocity: {vrad_earth}")
    Message(f"Radial velocity of Beta Pictoris b on 2021-11-11: {cstr('31.9'):y} km/s")
    Message(f"Corresponding output from Velocity.get(): {cstr(velocity_barry_frame_as_str):y} km/s", "?")
    Message(f"Radial velocity of Beta Pictoris b on 2021-11-11: {cstr('11.9'):y} km/s")
    Message(f"Corresponding output from Velocity.get(): {cstr(velocity_planet_as_str):y} km/s", "?")
