"""The ORDER bad pixel search marks the bad pixels of every order, not only of the last one."""
import numpy as np
from astropy.io import fits

from sothis.adapters.crires_lm import pyrecipe


def test_bad_pixels_of_all_orders_are_kept(monkeypatch):
    recipe = pyrecipe.load_recipe("cr2res_util_bpm_create")
    recipe.parse_parameters({"bpm_method": "ORDER"})
    image = np.random.default_rng(5).normal(0, 1, (90, 200))
    bad = [(15, 50), (45, 100), (75, 150)]  # one in each order
    for pixel in bad:
        image[pixel] = 500
    limits = {1: (5, 25), 2: (35, 55), 3: (65, 85)}
    recipe.detectors = [1]
    monkeypatch.setattr(recipe, "get_chip_extension", lambda chip, *a, **k: "CHIP1.INT1")
    monkeypatch.setattr(recipe, "get_order_trace", lambda table, order: (limits[order][0], None, limits[order][1]))
    monkeypatch.setattr(recipe, "make_index", lambda lo, hi: tuple(np.mgrid[lo:hi, 0:200]))
    trace = fits.BinTableHDU.from_columns([fits.Column(name="Order", format="J", array=np.array([1, 2, 3]))])
    science = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, name="CHIP1.INT1")])
    result = recipe.create_bpm_order(science, {"CHIP1.INT1": trace})[1].data
    assert all(result[pixel] == 1 for pixel in bad)
    assert result.sum() < 20 and result[:5].sum() == result[25:35].sum() == 0  # nothing between the orders
