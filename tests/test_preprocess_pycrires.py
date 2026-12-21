"""pycrires planet files have 5 columns but are single spectra, not all-rows files."""
import numpy as np

from sothis.analysis.preprocess import read_extracted


def _write(path, ncol):
    n = 50
    data = np.column_stack([np.linspace(2000, 2100, n), np.ones(n), np.full(n, 0.01), np.ones(n),
                            np.full(n, 2e37)][:ncol])
    np.savetxt(path, data, delimiter=" ")


def test_pycrires_planet_file_is_single_spectrum(tmp_path):
    p = tmp_path / "postavg_planet_spectrum_bgsub_nomodel_0.dat"
    _write(p, 5)
    spectrum, all_rows = read_extracted(p)
    assert not all_rows
    assert "additional_error" in spectrum.columns


def test_lm_planet_file_and_all_rows_file(tmp_path):
    p = tmp_path / "postavg_planet_spectrum_bgsub_anti_nomodel_0.dat"
    _write(p, 4)
    assert read_extracted(p)[1] is False
    a = tmp_path / "postavg_spectra_all_rows_bgsub_nomodel.dat"
    _write(a, 5)
    spectrum, all_rows = read_extracted(a)
    assert all_rows and "rho_px" in spectrum.columns
