"""Default whereistheplanet names, made from the target name."""
import pytest

from sothis.config import wip_system


@pytest.mark.parametrize("target, expected", [
    ("bet Pic", "betapic"),
    ("beta Pic", "betapic"),
    ("Beta Pictoris", "betapic"),
    ("HR 8799", "hr8799"),
    ("51 Eri", "51eri"),
    ("AB Pic", "abpic"),
])
def test_star_name_for_whereistheplanet(target, expected):
    assert wip_system(target) == expected
