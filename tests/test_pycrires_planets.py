"""Planet positions in the K/H/J worker: beta Pic d must be found without a config entry."""
import json

import numpy as np
import pytest

from sothis.adapters.pycrires import worker
from sothis.extraction.planet_positions import signed_separation


def _ctx(tmp_path, planets, **options):
    return dict(o={**worker.DEFAULTS, **options}, outdir=tmp_path, date="2025-09-30", planets=planets, wip=None)


def test_planet_d_found_automatically(tmp_path):
    ctx = _ctx(tmp_path, ["betapicb", "betapicd"], separations_mas={"betapicb": 523.49})
    b, d = worker.separations_px(ctx)
    assert b == pytest.approx(523.49 / 56)
    assert d == pytest.approx(signed_separation("betapicd", "2025-09-30") / 56)
    assert d < 0  # opposite side of the star from b
    saved = json.loads((tmp_path / "planet_separations.json").read_text())
    assert np.isclose(saved["separation_px"]["betapicd"], d)


def test_config_value_wins(tmp_path):
    ctx = _ctx(tmp_path, ["betapicd"], separations_mas={"betapicd": -1000.0})
    assert worker.separations_px(ctx) == [pytest.approx(-1000 / 56)]


def test_other_planets_still_use_whereistheplanet():
    assert worker.known_separation("betapicb", "2025-09-30") is None


def test_planet_c_on_the_right_side(tmp_path, monkeypatch):
    import sys
    import types

    pa = {"2020-01-01": 31.0, "2021-01-01": 211.0}
    fake = types.ModuleType("whereistheplanet.whereistheplanet")
    fake.predict_planet = lambda name, day: ((0, 0), (0, 0), (100.0, 1), (pa[str(day)[:10]], 0))
    monkeypatch.setitem(sys.modules, "whereistheplanet", types.ModuleType("whereistheplanet"))
    monkeypatch.setitem(sys.modules, "whereistheplanet.whereistheplanet", fake)
    for day, sign in (("2020-01-01", 1), ("2021-01-01", -1)):
        ctx = {**_ctx(tmp_path, ["betapicc"]), "date": day}
        assert worker.separations_px(ctx) == [pytest.approx(sign * 100 / 56)]
