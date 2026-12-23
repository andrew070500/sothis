"""Row files of an interrupted detection map are never reused (they gave a map with missing rows)."""
import pandas as pd
import pytest

from sothis.analysis import ccf_map


def _table(path):
    cols = {}
    for row in range(-3, 4):
        cols[f"2025-01-01_L3262_row{row}_1.wavelength"] = [1.0, 2.0]
        cols[f"2025-01-01_L3262_row{row}_1.flux"] = [float(row), 1.0]
    pd.DataFrame(cols).to_csv(path, index=False)
    return path


def test_interrupted_split_is_made_again(tmp_path, monkeypatch):
    source, dest = _table(tmp_path / "merged.csv"), tmp_path / "row_inputs"
    real, calls = pd.DataFrame.to_csv, []

    def stops_at_third(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(pd.DataFrame, "to_csv", stops_at_third)
        with pytest.raises(KeyboardInterrupt):
            ccf_map.get_or_create_row_csvs(source, dest)
    assert len(list(dest.glob("row_*.csv"))) == 2  # the leftovers

    rows, created, manifest, reused = ccf_map.get_or_create_row_csvs(source, dest)
    assert len(rows) == len(created) == 7 and not reused and manifest.is_file()


def test_complete_rows_are_reused_unless_forced(tmp_path):
    source, dest = _table(tmp_path / "merged.csv"), tmp_path / "row_inputs"
    rows, *_ = ccf_map.get_or_create_row_csvs(source, dest)
    assert ccf_map.get_or_create_row_csvs(source, dest)[3]
    good = rows["2"].read_text()
    rows["2"].write_text("spoiled")
    again, _, _, reused = ccf_map.get_or_create_row_csvs(source, dest, force=True)
    assert not reused and len(again) == 7 and again["2"].read_text() == good


def test_missing_row_file_is_made_again(tmp_path):
    source, dest = _table(tmp_path / "merged.csv"), tmp_path / "row_inputs"
    rows, *_ = ccf_map.get_or_create_row_csvs(source, dest)
    rows["1"].unlink()
    again, _, _, reused = ccf_map.get_or_create_row_csvs(source, dest)
    assert not reused and again["1"].is_file()
