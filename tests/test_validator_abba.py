"""A/B nod pairing: validation warnings, fix() trimming and raw sorting."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from sothis.adapters.crires_lm.validator import CRIRESLMValidator


class _Report:
    def __init__(self):
        self.warnings, self.passes = [], []

    def add_warning(self, msg):
        self.warnings.append(msg)

    def add_pass(self, msg):
        self.passes.append(msg)


def _frames(nods):
    return [SimpleNamespace(nod_position=n, path=Path(f"CRIRE.{i:03d}.fits"))
            for i, n in enumerate(nods)]


@pytest.mark.parametrize("nods, n_warn", [("AABB", 0), ("AAAB", 3), ("AAAABB", 1), ("AAABBB", 2)])
def test_check_abba(nods, n_warn):
    files = _frames(nods)
    A = [f for f in files if f.nod_position == "A"]
    B = [f for f in files if f.nod_position == "B"]
    report = _Report()
    CRIRESLMValidator()._check_abba(report, A, B)
    assert len(report.warnings) == n_warn


@pytest.mark.parametrize("nods, keep", [("AAAAAABBBB", 4), ("ABBAABBAA", 4), ("ABBA", 2), ("AAABBB", 2)])
def test_fix_abba_pairs_up(nods, keep):
    ds = SimpleNamespace(files=_frames(nods))
    actions = CRIRESLMValidator()._fix_abba(ds, [])
    A = [f for f in ds.files if f.nod_position == "A"]
    B = [f for f in ds.files if f.nod_position == "B"]
    assert len(A) == len(B) == keep
    assert bool(actions) == (len(nods) != 2 * keep)


def test_fix_abba_drops_latest():
    ds = SimpleNamespace(files=_frames("AAAAAABBBB"))
    CRIRESLMValidator()._fix_abba(ds, [])
    assert [f.path.name for f in ds.files if f.nod_position == "A"] == [
        "CRIRE.000.fits", "CRIRE.001.fits", "CRIRE.002.fits", "CRIRE.003.fits"]


def test_sort_files_keeps_frames_of_every_xml(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    from sothis.adapters.crires_lm.workflow.src.sort_files import sort_files

    src = tmp_path / "download"
    src.mkdir()
    names = ["CRIRE.a", "CRIRE.b", "CRIRE.c", "CRIRE.cal"]
    for n in names:
        fits.PrimaryHDU().writeto(src / f"{n}.fits")
    (src / "one.xml").write_text('<f name="CRIRE.a"/>\n<f name="CRIRE.cal"/>')
    (src / "two.xml").write_text('<f name="CRIRE.b"/>\n<f name="CRIRE.cal"/>')
    (src / "three.xml").write_text('<f name="CRIRE.c"/>\n<f name="CRIRE.cal"/>')
    ds = SimpleNamespace(path=src, files=[SimpleNamespace(path=src / f"{n}.fits") for n in names])

    raw = sort_files(ds, tmp_path / "night")
    assert sorted(p.name for p in raw.glob("*.fits")) == sorted(f"{n}.fits" for n in names)


def test_sort_files_nothing_left(tmp_path):
    from sothis.adapters.crires_lm.workflow.src.sort_files import sort_files
    src = tmp_path / "download"
    src.mkdir()
    ds = SimpleNamespace(path=src, files=[])
    with pytest.raises(FileNotFoundError):
        sort_files(ds, tmp_path / "night")
