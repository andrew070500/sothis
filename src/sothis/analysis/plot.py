"""Plot a planet CCF (planet and anti curves in S/N units).

Both curves are divided by the standard deviation of the anti-CCF outside
+-(70 + 30) km/s.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("sothis")

PEAK_KMS = 70
FONT_SIZE = 30
RCPARAMS = {
    "font.family": "serif",
    "font.size": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE * 1.2,
    "legend.fontsize": FONT_SIZE * 0.8,
    "xtick.labelsize": FONT_SIZE * 0.9,
    "ytick.labelsize": FONT_SIZE * 0.9,
    "xtick.bottom": True,
    "xtick.labelbottom": True,
    "xtick.top": False,
    "xtick.labeltop": False,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "ytick.right": False,
    "ytick.labelright": False,
    "ytick.left": True,
    "ytick.labelleft": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "xtick.minor.size": 3,
    "xtick.major.width": 1,
    "xtick.minor.width": 1,
    "ytick.major.size": 5,
    "ytick.minor.size": 3,
    "ytick.major.width": 1,
    "ytick.minor.width": 1,
    "legend.frameon": False,
    "legend.loc": "best",
    "legend.shadow": True,
    "legend.framealpha": 1,
    "axes.linewidth": 1,
    "axes.labelcolor": "k",
    "axes.edgecolor": "k",
    "axes.grid": False,
    "xtick.color": "k",
    "ytick.color": "k",
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "axes.labelpad": 6,
    "hatch.linewidth": 3,
    "hatch.color": "w",
    "grid.color": "gray",
    "grid.alpha": 0.5,
    "axes.facecolor": "w",
}


def ccf_in_snr(ccf: pd.DataFrame, peak_kms: float = PEAK_KMS) -> tuple[np.ndarray, np.ndarray, float]:
    """(planet S/N, anti S/N, velocity of the planet-CCF maximum)."""
    peak_out = ccf["velocity"].between(-peak_kms - 30, peak_kms + 30)
    # the noise the CCF script used; older files: the scatter of the anti-CCF
    noise = float(ccf["noise"].iloc[0]) if "noise" in ccf else ccf["anti_ccf"][~peak_out].std()
    peak_v = float(ccf.iloc[int(np.argmax(ccf.iloc[:, 1])), 0])
    return (ccf["ccf"] / noise).to_numpy(), (ccf["anti_ccf"] / noise).to_numpy(), peak_v


def plot_ccf(ccf_path: str | Path, png: str | Path | None = None, title: str = "", show: bool = False) -> Path:
    """Plot a .ccf (velocity, ccf, anti_ccf); returns the PNG path (default: next to the .ccf)."""
    import matplotlib

    if not show:
        matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
    import matplotlib.pyplot as plt

    ccf_path = Path(ccf_path)
    if ccf_path.suffix != ".ccf":
        raise ValueError(f"{ccf_path.name}: expected a .ccf file")
    png = Path(png) if png else ccf_path.with_suffix(".png")
    ccf = pd.read_csv(ccf_path)
    snr, anti, peak_v = ccf_in_snr(ccf)
    log.info("%s: CCF peak at %s km/s", ccf_path.name, f"{peak_v:g}")

    with matplotlib.rc_context(RCPARAMS):
        fig, ax = plt.subplots(figsize=(16, 9))
        ax.plot(ccf["velocity"], snr, color="k", lw=2, label="Planet-CCF")
        ax.plot(ccf["velocity"], anti, color="grey", lw=1, label="Anti-CCF")
        if "noise" in ccf and "auto_ccf" in ccf:
            ax.plot(ccf["velocity"], ccf["auto_ccf"] / ccf["noise"], color="C2", lw=1, ls="--", label="Model's own CCF, scaled")
            ax.legend(loc="upper right", frameon=False, fontsize="small")
        ax.set_xlabel(r"Velocity [$km\,s^{-1}$]")
        ax.set_ylabel("S/N")
        ax.set_title(title, x=0.1, y=0.85)
        fig.savefig(png)
        if show:
            plt.show()
        plt.close(fig)
    return png


def main(argv: list[str] | None = None) -> int:
    """Command-line entry: plot one ``.ccf`` file to a png."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ccf", help=".ccf file from weighted_ccf_refactored.py")
    p.add_argument("--png")
    p.add_argument("--title", default="")
    p.add_argument("--show", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("wrote %s", plot_ccf(a.ccf, a.png, a.title, a.show))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
