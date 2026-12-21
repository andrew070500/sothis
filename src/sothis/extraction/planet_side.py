"""Fix the planet side of L/M spectra extracted before the planet-side fix.

PSF_subtraction_all_rows.py used to write the spectrum at rho = psfcenter + sep
as the planet and the one at psfcenter - sep as the anti spectrum. The planet
is on the - side (the old analysis compensated by reading the _anti_ file as
the planet; pycrires K nights already use that side). This tool, once per
night, swaps the two planet files and flips the sign of rho_px in the all-rows
file, so already extracted nights need no new PSF subtraction. New extractions
write ``.planet_side`` / ``.planet_side_all_rows`` and are skipped, and so is
every night already fixed (and pycrires nights).

    python -m sothis.extraction.planet_side <project folder> [--dry-run]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

PLANET_SIDE = "minus_sep"
PLANET = "postavg_planet_spectrum_bgsub_nomodel_"
ANTI = "postavg_planet_spectrum_bgsub_anti_nomodel_"
ALL_ROWS = "postavg_spectra_all_rows_bgsub_nomodel.dat"


def is_pycrires(night: Path) -> bool:
    """pycrires nights (K band) already put the planet on the right side."""
    return (night / "extr" / ".pycrires_state").is_dir() or (night / "star.dat").exists()


def fix_night(night: Path, dry_run: bool = False) -> list[str]:
    """Fix one night folder; returns what was done."""
    done = []
    if is_pycrires(night):
        return done
    marker = night / ".planet_side"
    planets = sorted(night.glob(PLANET + "*.dat"))
    if planets and not marker.exists():
        for p in planets:
            a = night / p.name.replace(PLANET, ANTI)
            if not a.exists():
                raise FileNotFoundError(f"{a} missing: can't swap {p.name}")
            done.append(f"swap {p.name} <-> {a.name}")
            if not dry_run:
                tmp = p.with_suffix(".swap")
                os.replace(p, tmp)
                os.replace(a, p)
                os.replace(tmp, a)
        if not dry_run:
            marker.write_text(PLANET_SIDE + "\n")
    rows = night / ALL_ROWS
    rows_marker = night / ".planet_side_all_rows"
    if rows.exists() and not rows_marker.exists():
        done.append(f"flip rho_px sign in {ALL_ROWS}")
        if not dry_run:
            table = pd.read_csv(rows, sep=" ", header=None, dtype=float)
            table[4] = -table[4]
            table = table.sort_values([4, 0], kind="stable")
            tmp = rows.with_suffix(".tmp")
            table.to_csv(tmp, index=False, header=False, sep=" ", na_rep="nan")
            os.replace(tmp, rows)
            rows_marker.write_text(PLANET_SIDE + "\n")
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="only print what would change")
    args = ap.parse_args(argv)
    nights = sorted(d for d in args.project.iterdir() if d.is_dir() and (d / "extr").is_dir())
    for night in nights:
        done = fix_night(night, args.dry_run)
        label = "pycrires, unchanged" if is_pycrires(night) else ("; ".join(done) or "already fixed")
        print(f"{night.name}: {label}")
    if not args.dry_run:
        print("Now rerun: sothis analyse <config> --steps collect preprocess merge ccf plot --force")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
