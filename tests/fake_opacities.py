"""Made-up opacity files in petitRADTRANS's format, small enough for the tests."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

PRESSURES = np.logspace(-6, 3, 10)
TEMPERATURES = np.array([300.0, 700.0, 1200.0, 1800.0, 2500.0, 3500.0])
LINES = {"H2O": ("H2O", "1H2-16O", "FAKE", 18.01), "CO": ("CO", "12C-16O", "FAKE", 28.01)}


def cross_sections(wavenumber: np.ndarray, seed: int, per_cm: float) -> np.ndarray:
    """(pressure, temperature, wavenumber) cross-sections [cm2]: Lorentz lines, broader with pressure."""
    rng = np.random.default_rng(seed)
    n = int(per_cm * np.ptp(wavenumber))
    centre = rng.uniform(wavenumber[0], wavenumber[-1], n)
    strength = 10 ** rng.uniform(-23.5, -20.0, n)
    energy = rng.uniform(300, 9000, n)  # lower-state energy [K]
    out = np.zeros((len(PRESSURES), len(TEMPERATURES), len(wavenumber)))
    for i, p in enumerate(PRESSURES):
        for j, t in enumerate(TEMPERATURES):
            width = np.hypot(0.06 * p * (296 / t) ** 0.6, 0.006 * np.sqrt(t / 1000))
            s = strength * np.exp(-energy * (1 / t - 1 / 1500)) * (1500 / t)
            for c, a in zip(centre, s):
                lo, hi = np.searchsorted(wavenumber, (c - 12, c + 12))
                x = wavenumber[lo:hi] - c
                out[i, j, lo:hi] += a * width / np.pi / (x ** 2 + width ** 2)
    return np.maximum(out, 1e-40)


def write_input_data(folder: str | Path, wl_um=(2.30, 2.33), step=1, per_cm=0.8, seed=1) -> Path:
    """Write H2O, CO and the H2-H2 and H2-He CIA below ``folder`` as petitRADTRANS lays them out."""
    folder = Path(folder)
    n = int(np.log(wl_um[1] / wl_um[0]) * 1e6 / step)
    wavenumber = 1e4 / wl_um[1] * np.exp(np.arange(n) * step * 1e-6)
    for k, (base, isotope, source, mass) in enumerate(LINES.values()):
        path = folder / "opacities/lines/line_by_line" / base / isotope
        path.mkdir(parents=True)
        with h5py.File(path / f"{isotope}__{source}.R1e6_0.3-28mu.xsec.petitRADTRANS.h5", "w") as f:
            f["bin_edges"], f["p"], f["t"] = wavenumber, PRESSURES, TEMPERATURES
            f["xsecarr"], f["mol_mass"] = cross_sections(wavenumber, seed + k, per_cm), np.array([mass])
            f["mol_name"], f["DOI"] = np.array([b"x"]), np.array([b"x"])
    for a, b, mass, level in (("H2", "H2", (2.016, 2.016), 3e-6), ("H2", "He", (2.016, 4.003), 1e-6)):
        path = folder / f"opacities/continuum/collision_induced_absorptions/{a}--{b}/{a}--{b}-NatAbund"
        path.mkdir(parents=True)
        cia_wavenumber, t = np.linspace(500, 12000, 400), np.array([200.0, 1000.0, 2000.0, 3000.0])
        alpha = level * (1 + t[:, None] / 2000) * np.exp(-((cia_wavenumber - 4200) / 900) ** 2) + 1e-10
        with h5py.File(path / f"{a}--{b}-NatAbund__BoRi.R831_0.6-250mu.ciatable.petitRADTRANS.h5", "w") as f:
            f["wavenumbers"], f["t"], f["alpha"] = cia_wavenumber, t, alpha
            f["mol_mass"], f["mol_name"] = np.array(mass), np.array([a.encode(), b.encode()])
            f["DOI"] = np.array([b"x"])
    return folder
