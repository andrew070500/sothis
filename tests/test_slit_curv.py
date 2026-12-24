"""K, H, J: the slit is fitted with a straight line, also with newer ESO pipelines."""
from pathlib import Path

from sothis.adapters.pycrires import worker

NEW = "# --degree\ncr2res.cr2res_util_slit_curv.trace_nb=-1\ncr2res.cr2res_util_slit_curv.degree=2\ncr2res.cr2res_util_slit_curv.display=0\n"


class Pipeline:
    def __init__(self, folder, default):
        self.config_folder, self.default, self.calls = Path(folder), default, []

    def _create_config(self, recipe, method, verbose):
        (self.config_folder / f"{method}.rc").write_text(self.default)

    def util_slit_curv(self, **kw):
        self.calls.append((self.config_folder / "util_slit_curv.rc").read_text())


def test_new_pipeline_is_told_to_fit_a_straight_slit(tmp_path):
    p = Pipeline(tmp_path, NEW)
    worker._slit_curv(p, {"verbose": False})
    assert p.calls == [NEW.replace("degree=2", "degree=1")]


def test_old_pipeline_without_the_option_is_unchanged(tmp_path):
    old = NEW.replace("cr2res.cr2res_util_slit_curv.degree=2\n", "")
    p = Pipeline(tmp_path, old)
    worker._slit_curv(p, {"verbose": False})
    assert p.calls == [old]
