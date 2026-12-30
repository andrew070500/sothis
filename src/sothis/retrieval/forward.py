"""Emission spectrum of a self-luminous planet with BeAR, as the spectrograph sees it."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np

from .opacities import CLOUD_CROSS_SECTION, CLOUD_GASES, bear_symbols, cloud_folder

C_KMS = 299792.458
AMU = 1.66053907e-24  # g
R_JUP_AU = 7.1492e9 / 1.495978707e13
HE_TO_H2 = 0.136 / 0.86  # number ratio, as in the CCF templates
INSTALL = ("BeAR is not installed. It is optional: pip install ./packaging/bear in the environment of SOTHIS "
           "(Linux only, see docs/retrieval.md)")


@contextlib.contextmanager
def quiet(target: str | None = os.devnull):
    """Send what BeAR's C++ code prints to ``target`` (default: nowhere)."""
    import sys

    sys.stdout.flush()
    saved = os.dup(1)
    with open(target, "ab") as f:
        os.dup2(f.fileno(), 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)


def load_bear():
    """BeAR's Python module, or an ImportError that says how to install it."""
    try:
        from sothis_bear import bear
    except ImportError as exc:
        raise ImportError(INSTALL) from exc
    return bear


def gpu_available() -> bool:
    """True if there is an NVIDIA GPU with a driver new enough for BeAR's build (CUDA 13: driver 580)."""
    import ctypes

    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    version, count = ctypes.c_int(), ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDriverGetVersion(ctypes.byref(version)) or cuda.cuDeviceGetCount(ctypes.byref(count)):
        return False
    return version.value >= 13000 and count.value > 0


# ---------------------------------------------------------------- atmosphere
def eddington_profile(pressure, t_int: float, kappa_ir: float, log_g: float) -> np.ndarray:
    """Temperature [K] at ``pressure`` [bar]: the profile of the CCF templates (create_model_prt.py)."""
    tau = np.asarray(pressure) * 1e6 * kappa_ir / 10 ** log_g
    return (0.75 * t_int ** 4 * (2 / 3 + tau)) ** 0.25


def node_profile(pressure, t_bottom: float, ratios, node_pressure) -> np.ndarray:
    """Free profile: temperature at the deepest node, then each node = ``ratio`` x the one below it.

    Ratios up to 1 exclude an inversion. Between the nodes: monotonic cubic (PCHIP) in log pressure.
    """
    from scipy.interpolate import PchipInterpolator

    nodes = t_bottom * np.cumprod(np.concatenate([[1.0], ratios]))
    order = np.argsort(node_pressure)
    return PchipInterpolator(np.log10(node_pressure)[order], nodes[order])(np.log10(pressure))


def gradient_profile(pressure, t_1bar: float, gradients, node_pressure) -> np.ndarray:
    """Smooth free profile: temperature at 1 bar and the gradient dlnT/dlnP at every node.

    Between the nodes the gradient is a straight line in log pressure, so the temperature has no steps.
    Gradients of 0 or more exclude an inversion.
    """
    from scipy.interpolate import make_interp_spline

    order = np.argsort(node_pressure)
    ln_t = make_interp_spline(np.log(node_pressure)[order], np.asarray(gradients, float)[order], k=1).antiderivative()
    return t_1bar * np.exp(ln_t(np.log(pressure)) - ln_t(0.0))


def cloud_abundance(pressure, base: float, kappa: float, fsed: float, mean_weight) -> np.ndarray:
    """Cloud: opacity ``kappa`` [cm2/g] at its base [bar], falling as (P/base)^fsed above, none below.

    Returned as the abundance of a made-up gas with a constant cross-section, which BeAR can treat on any grid.
    """
    pressure = np.asarray(pressure)
    opacity = np.where(pressure <= base, kappa * (pressure / base) ** fsed, 0.0)
    return opacity * mean_weight * AMU / CLOUD_CROSS_SECTION


def cloud_mixture(slope: float) -> dict[float, float]:
    """{slope of a made-up gas: its share} that gives opacity ~ wavelength^``slope``.

    A mixture of the two nearest gases: within 2% of the power law from 1.4 to 5.3 um.
    """
    known = np.array(sorted(CLOUD_GASES))
    if not known[0] <= slope <= known[-1]:
        raise ValueError(f"cloud_slope has to be between {known[0]:g} and {known[-1]:g}, not {slope:g}")
    k = min(int(np.searchsorted(known, slope, side="right")) - 1, len(known) - 2)
    upper = float((slope - known[k]) / (known[k + 1] - known[k]))
    return {float(known[k]): 1 - upper, float(known[k + 1]): upper}


class Planet:
    """BeAR's emission model on the wavenumber grid of ``tables`` (made by :func:`opacities.build`)."""

    def __init__(self, tables: str | Path, species: list[str], gpu: bool = False,
                 clouds: bool | str = False,
                 levels: int = 60, pressure_range=(1e2, 1e-6), log: str | None = None):
        bear = load_bear()
        tables = Path(tables)
        self.tables = tables
        self.symbols = bear_symbols(species)
        self.species = list(species)
        self.cloud_slopes = [] if not clouds else list(CLOUD_GASES) if clouds == "power" else [0.0]
        self.pressure = np.logspace(*np.log10(pressure_range), levels)  # bottom to top
        config = bear.Config()
        config.use_gpu = bool(gpu)
        config.forward_model_type = "emission"
        config.cross_section_file_path = f"{tables}/"
        config.wavenumber_file_path = str(tables / "wavenumber_full.dat")
        config.spectral_disecretisation = 0
        config.spectral_resolution = 1e-9  # smaller than any step: every wavenumber of the file is used
        full = np.loadtxt(tables / "wavenumber_full.dat", skiprows=1)
        names = ["CIA-H2-H2", "CIA-H2-He", "H2", "He"] + [self.symbols[s] for s in species]
        folders = ["CIA-H2-H2", "CIA-H2-He", "Rayleigh", "Rayleigh"] + list(species)
        names += [CLOUD_GASES[s] for s in self.cloud_slopes]
        folders += [cloud_folder(s) for s in self.cloud_slopes]
        with quiet(log or os.devnull):
            # limits just inside the file's grid: BeAR adds the point beyond each of them
            grid = bear.SpectralGrid(config, 1e4 / (0.5 * (full[-1] + full[-2])), 1e4 / (0.5 * (full[0] + full[1])))
            self.model = bear.EmissionModel(config, grid, levels, "scm", [], names, folders)
        self._keep = (config, grid)
        wavenumber = np.array(grid.wavenumber_list)
        if len(wavenumber) != len(full):
            raise RuntimeError(f"BeAR uses {len(wavenumber)} of {len(full)} wavenumbers")
        self.wavelength = 1e7 / wavenumber[::-1]  # nm, increasing

    def load_all(self) -> None:
        """Read every opacity file now. BeAR reads each one when a model first needs it; done before
        the processes of a pool start, they share one copy in memory."""
        known = {float(line.split()[1]) for s in self.species
                 for line in (self.tables / s / "filelist.dat").read_text().splitlines()[1:]}
        t = np.array(sorted(known))
        for middle in 0.5 * (t[1:] + t[:-1]):  # needs the files of both temperatures around it, at all pressures
            self.spectrum(np.full(len(self.pressure), middle), dict.fromkeys(self.species, 1e-4), 4.0)

    def spectrum(self, temperature, abundances: dict[str, float], log_g: float, cloud=None) -> np.ndarray:
        """Flux at the top of the atmosphere [erg/s/cm2/cm] at ``self.wavelength``.

        ``abundances``: volume mixing ratios, constant with height. ``cloud``: (base [bar], kappa [cm2/g], fsed) and, with
        ``clouds="power"``, the slope: opacity ~ wavelength^slope, kappa at CLOUD_WAVELENGTH.
        """
        n = len(self.pressure)
        total = sum(abundances.values())
        h2 = (1 - total) / (1 + HE_TO_H2)
        names = ["H2", "He"] + [self.symbols[s] for s in self.species]
        values = [h2, h2 * HE_TO_H2] + [abundances[s] for s in self.species]
        mixing = np.tile(values, (n, 1))
        if self.cloud_slopes:
            extra = np.zeros(n) if cloud is None else cloud_abundance(self.pressure, *cloud[:3], 2.33)
            share = {0.0: 1.0} if cloud is None or len(cloud) == 3 else cloud_mixture(cloud[3])
            names += [CLOUD_GASES[s] for s in self.cloud_slopes]
            mixing = np.column_stack([mixing] + [extra * share.get(s, 0.0) for s in self.cloud_slopes])
        flux = self.model.calcSpectrum(10 ** log_g, 1.0, 1.0, self.pressure, np.asarray(temperature, float), names,
                                       mixing, [], False)
        return np.array(flux)[::-1] * 1e7  # W/m2/um -> erg/s/cm2/cm


# ---------------------------------------------------------------- what the instrument does
def broadening_kernel(step_kms: float, vsini: float, epsilon: float, resolution: float) -> np.ndarray:
    """Rotation (Gray, linear limb darkening ``epsilon``) and instrument (Gaussian, FWHM c/``resolution``)."""
    sigma = C_KMS / resolution / 2.3548
    half = int(np.ceil((max(vsini, 0) + 5 * sigma) / step_kms)) + 1
    fine = 5  # the rotation profile has sharp edges: average it over each step
    v = (np.arange(-half * fine - fine // 2, half * fine + fine // 2 + 1)) * step_kms / fine
    gauss = np.exp(-0.5 * (v / sigma) ** 2)
    if vsini > 0:
        x2 = np.clip(1 - (v / vsini) ** 2, 0, None)
        rotation = 2 * (1 - epsilon) * np.sqrt(x2) + 0.5 * np.pi * epsilon * x2
        if rotation.sum() > 0:
            gauss = np.convolve(gauss, rotation, mode="same")
    kernel = gauss.reshape(-1, fine).sum(axis=1)
    return kernel / kernel.sum()


class Grid:
    """The model wavelengths: stretches with a constant step in ln(wavelength), and gaps between them."""

    def __init__(self, wavelength: np.ndarray):
        self.wavelength = np.asarray(wavelength)
        self.log = np.log(self.wavelength)
        d = np.diff(self.log)
        self.step = float(np.median(d))
        cuts = np.nonzero(d > 1.5 * self.step)[0] + 1
        self.first = np.concatenate([[0], cuts])
        self.last = np.concatenate([cuts, [len(self.log)]])

    @property
    def step_kms(self) -> float:
        """Velocity between two points."""
        return self.step * C_KMS

    def convolve(self, flux: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """``flux`` convolved stretch by stretch; the ends are padded with their edge values."""
        half = len(kernel) // 2
        out = np.empty_like(flux)
        for a, b in zip(self.first, self.last):
            out[a:b] = np.convolve(np.pad(flux[a:b], half, mode="edge"), kernel, mode="valid")
        return out

    def positions(self, wavelength: np.ndarray) -> np.ndarray:
        """Where each wavelength falls, in grid points (fractional); nan outside the stretches."""
        x = np.log(wavelength)
        k = np.clip(np.searchsorted(self.log[self.first], x, side="right") - 1, 0, None)
        pos = self.first[k] + (x - self.log[self.first[k]]) / self.step
        return np.where((pos >= self.first[k]) & (pos <= self.last[k] - 1), pos, np.nan)


def read_star(path: str | Path, wavelength: np.ndarray) -> np.ndarray:
    """Stellar flux at ``wavelength`` [nm], scaled so that planet flux / this = contrast for a 1 R_Jup planet.

    Same file as for the CCF templates: wavelength [A], log10 flux [erg/s/cm2/A] at 1 AU.
    """
    data = np.loadtxt(path)
    flux = 10 ** np.interp(wavelength, data[:, 0] / 10, data[:, 1]) * 1e8  # per A -> per cm
    return flux / R_JUP_AU ** 2
