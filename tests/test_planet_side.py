"""Old L/M extractions: planet/anti swapped once, all-rows rho_px sign flipped once."""
import numpy as np
import pandas as pd

from sothis.extraction.planet_side import fix_night


def test_fix_night_once(tmp_path):
    night = tmp_path / "2025-09-25_L3262"
    (night / "extr").mkdir(parents=True)
    (night / "postavg_planet_spectrum_bgsub_nomodel_0.dat").write_text("plus\n")
    (night / "postavg_planet_spectrum_bgsub_anti_nomodel_0.dat").write_text("minus\n")
    rows = night / "postavg_spectra_all_rows_bgsub_nomodel.dat"
    np.savetxt(rows, [[3000, 1, 0.1, 1, -2], [3000, 2, 0.1, 1, 5]], delimiter=" ")
    assert len(fix_night(night)) == 2
    assert (night / "postavg_planet_spectrum_bgsub_nomodel_0.dat").read_text() == "minus\n"
    assert sorted(pd.read_csv(rows, sep=" ", header=None)[4]) == [-5, 2]
    assert fix_night(night) == []  # second run changes nothing
    assert (night / "postavg_planet_spectrum_bgsub_nomodel_0.dat").read_text() == "minus\n"


def test_pycrires_night_untouched(tmp_path):
    night = tmp_path / "2025-09-30_K2148"
    (night / "extr").mkdir(parents=True)
    (night / "star.dat").write_text("s")
    (night / "postavg_planet_spectrum_bgsub_nomodel_0.dat").write_text("planet\n")
    assert fix_night(night) == []
