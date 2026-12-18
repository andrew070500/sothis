"""Run the CRIRES_LM Python recipes without pyesorex / pycpl.

The CRIRES_LM workflow has a few recipes written in Python
(``workflow/recipes/*.py``: combine sky, BPM creation, slit curvature, molecfit
prepare/apply). They are normally run by ESO's ``pyesorex``, which needs
``pycpl`` and therefore a compiled CPL >= 7.4. The recipes themselves do their
work with numpy/scipy/astropy and only use a small part of the ``cpl.ui`` /
``cpl.core`` API (frames, SOF files, parameters, messages). This module
provides that part in pure Python and runs a recipe the way pyesorex does::

    python -m sothis.adapters.crires_lm.pyrecipe cr2res_util_combine_sky [--param=value ...] file.sof

so the CRIRES+ L/M reduction needs only ``esorex`` with the cr2res and molecfit
recipes (C), on any machine. ``cr2res_wave_molecfit_prepare`` also uses
``pyesorex.Pyesorex`` to read the defaults of the C recipe ``molecfit_model``;
here they come from ``esorex --create-config``. The real ``cpl`` and
``pyesorex`` packages are never imported here;
set ``SOTHIS_USE_PYESOREX=1`` to make the reduction script call ``pyesorex``
instead.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Iterable

RECIPES = Path(__file__).resolve().parent / "workflow" / "recipes"


# --------------------------------------------------------------------------- cpl.core
class Msg:
    """Minimal stand-in for ``cpl.core.Msg``: messages go to stderr as ``[LEVEL] component: text``."""

    level = "info"
    _order = {"debug": 0, "info": 1, "warning": 2, "error": 3}
    _config = {"indent": 0}

    @classmethod
    def get_config(cls) -> dict:
        """Message settings (only ``indent`` is used)."""
        return dict(cls._config)

    @classmethod
    def set_config(cls, **kwargs) -> None:
        """Change message settings, e.g. ``indent``."""
        cls._config.update(kwargs)

    @classmethod
    def _emit(cls, level: str, component: str, message: str) -> None:
        """Print ``message`` if ``level`` is at or above the current level."""
        if cls._order[level] >= cls._order.get(cls.level, 1):
            pad = "  " * max(0, int(cls._config.get("indent", 0)))
            print(f"[{level.upper():>7}] {component}: {pad}{message}", file=sys.stderr, flush=True)

    @classmethod
    def debug(cls, component: str, message: str) -> None:
        """Debug message."""
        cls._emit("debug", component, message)

    @classmethod
    def info(cls, component: str, message: str) -> None:
        """Info message."""
        cls._emit("info", component, message)

    @classmethod
    def warning(cls, component: str, message: str) -> None:
        """Warning message."""
        cls._emit("warning", component, message)

    @classmethod
    def error(cls, component: str, message: str) -> None:
        """Error message."""
        cls._emit("error", component, message)


# --------------------------------------------------------------------------- cpl.ui
class Frame:
    """A file with its SOF tag (``cpl.ui.Frame`` subset)."""

    def __init__(self, file: str | Path, tag: str = "", group: Any = None, **_: Any) -> None:
        self.file = str(file)
        self.tag = tag
        self.group = group

    def as_hdulist(self):
        """Open the file with astropy and return the HDUList."""
        from astropy.io import fits

        return fits.open(self.file)

    def __repr__(self) -> str:
        return f"Frame({self.file!r}, tag={self.tag!r})"


class FrameSet(list):
    """List of :class:`Frame`; built from a list of frames or from an SOF file (``path TAG`` per line)."""

    def __init__(self, source: str | Path | Iterable[Frame] | None = None) -> None:
        super().__init__()
        if source is None:
            return
        if isinstance(source, (str, Path)):
            base = Path(source).resolve().parent
            for line in Path(source).read_text().splitlines():
                parts = line.split()
                if not parts or parts[0].startswith("#"):
                    continue
                path = Path(parts[0]).expanduser()
                if not path.is_absolute():
                    # pyesorex resolves relative paths against the working directory
                    path = Path.cwd() / path if (Path.cwd() / path).exists() else base / path
                self.append(Frame(path, tag=parts[1] if len(parts) > 1 else ""))
        else:
            self.extend(source)


def _convert(value: Any, like: Any) -> Any:
    """Convert a command-line string ``value`` to the type of ``like`` (the parameter default)."""
    if not isinstance(value, str):
        return value
    if isinstance(like, bool):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "t"):
            return True
        if low in ("false", "0", "no", "f"):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    if isinstance(like, int):
        return int(value)
    if isinstance(like, float):
        return float(value)
    return value


class ParameterValue:
    """A named recipe parameter with a default (``cpl.ui.ParameterValue`` subset)."""

    def __init__(self, name: str, context: str = "", description: str = "", default: Any = None, **_: Any) -> None:
        self.name = name
        self.context = context
        self.description = description
        self.default = default
        self._value = default

    @property
    def value(self) -> Any:
        """Current value (the default until set)."""
        return self._value

    @value.setter
    def value(self, new: Any) -> None:
        self._value = _convert(new, self.default)


class ParameterRange(ParameterValue):
    """Parameter with ``min``/``max`` (bounds are checked)."""

    def __init__(self, name: str, context: str = "", description: str = "", default: Any = None,
                 min: Any = None, max: Any = None, **kw: Any) -> None:  # noqa: A002
        super().__init__(name, context, description, default, **kw)
        self.min, self.max = min, max

    @ParameterValue.value.setter
    def value(self, new: Any) -> None:
        new = _convert(new, self.default)
        if (self.min is not None and new < self.min) or (self.max is not None and new > self.max):
            raise ValueError(f"{self.name}={new} outside [{self.min}, {self.max}]")
        self._value = new


class ParameterEnum(ParameterValue):
    """Parameter restricted to ``alternatives``."""

    def __init__(self, name: str, context: str = "", description: str = "", default: Any = None,
                 alternatives: Iterable[Any] = (), **kw: Any) -> None:
        super().__init__(name, context, description, default, **kw)
        self.alternatives = tuple(alternatives)

    @ParameterValue.value.setter
    def value(self, new: Any) -> None:
        new = _convert(new, self.default)
        if self.alternatives and new not in self.alternatives:
            raise ValueError(f"{self.name}={new!r}; choose from {self.alternatives}")
        self._value = new


class ParameterList(list):
    """List of parameters, also indexable by parameter name."""

    def __init__(self, params: Iterable[ParameterValue] = ()) -> None:
        super().__init__(params)

    def __getitem__(self, key):
        if isinstance(key, str):
            for p in self:
                if p.name == key or f"{p.context}.{p.name}" == key:
                    return p
            raise KeyError(key)
        return super().__getitem__(key)


class PyRecipe:
    """Base class of the Python recipes (``cpl.ui.PyRecipe`` subset)."""

    _name = "PyRecipe"

    @property
    def name(self) -> str:
        """Recipe name."""
        return self._name


# --------------------------------------------------------------------------- pyesorex
def _parse_esorex_value(text: str) -> Any:
    """Convert a value from an esorex config file to Python (TRUE/FALSE/NULL, int, float, str)."""
    special = {"TRUE": True, "FALSE": False, "NULL": None}
    if text in special:
        return special[text]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_esorex_config(path: str | Path) -> list[ParameterValue]:
    """Read ``KEY=value`` lines of an esorex recipe config into parameters (comments skipped)."""
    params = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if "." in key:  # fully qualified esorex names, e.g. molecfit.molecfit_model.TMP_PATH
            key = key.rsplit(".", 1)[1]
        params.append(ParameterValue(key, default=_parse_esorex_value(value.strip())))
    return params


class _RecipeParameters(ParameterList):
    """Recipe parameters that accept ``params[name] = value`` like pyesorex's."""

    def __setitem__(self, key, value):
        if isinstance(key, str):
            try:
                param = self[key]
            except KeyError:
                self.append(ParameterValue(key, default=value))
                return
            # keep the Python type given, except int -> float for float
            # parameters (pycpl stores doubles as float)
            if isinstance(param.default, float) and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            param._value = value
            return
        super().__setitem__(key, value)


class Pyesorex:
    """Stand-in for ``pyesorex.pyesorex.Pyesorex``, only for reading a C recipe's parameters.

    Setting ``recipe`` asks the installed ``esorex`` for that recipe's default
    configuration (``esorex --create-config``); ``recipe_parameters`` then holds
    those parameters and can be changed by name.
    """

    def __init__(self) -> None:
        self._recipe = None
        self.recipe_parameters = _RecipeParameters()

    @property
    def recipe(self) -> str | None:
        """Name of the C recipe whose parameters are loaded."""
        return self._recipe

    @recipe.setter
    def recipe(self, name: str) -> None:
        import os
        import subprocess
        import tempfile

        self._recipe = name
        esorex = os.environ.get("ESOREX", "esorex")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / f"{name}.rc"
            result = subprocess.run([esorex, f"--create-config={cfg}", name],
                                    capture_output=True, text=True, cwd=tmp)
            if result.returncode != 0 or not cfg.exists():
                raise RuntimeError(
                    f"'{esorex} --create-config' failed for recipe {name}; is the molecfit "
                    f"pipeline installed for esorex?\n{result.stdout}\n{result.stderr}"
                )
            self.recipe_parameters = _RecipeParameters(read_esorex_config(cfg))


def install_cpl_shim() -> None:
    """Register this module's classes as ``cpl``, ``cpl.core`` and ``cpl.ui`` in ``sys.modules``."""
    cpl = types.ModuleType("cpl")
    core = types.ModuleType("cpl.core")
    ui = types.ModuleType("cpl.ui")
    core.Msg = Msg
    for name in ("Frame", "FrameSet", "ParameterValue", "ParameterRange", "ParameterEnum",
                 "ParameterList", "PyRecipe"):
        setattr(ui, name, globals()[name])
    cpl.core, cpl.ui = core, ui
    pyesorex = types.ModuleType("pyesorex")
    pyesorex_mod = types.ModuleType("pyesorex.pyesorex")
    pyesorex_mod.Pyesorex = Pyesorex
    pyesorex.pyesorex = pyesorex_mod
    sys.modules.update({"cpl": cpl, "cpl.core": core, "cpl.ui": ui,
                        "pyesorex": pyesorex, "pyesorex.pyesorex": pyesorex_mod})


def load_recipe(name: str, folder: Path = RECIPES):
    """Import ``<folder>/<name>.py`` (with the cpl shim) and return an instance of its class ``name``."""
    install_cpl_shim()
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))  # recipes import cr2res_recipe from their own folder
    path = folder / f"{name}.py"
    if not path.exists():
        available = sorted(p.stem for p in folder.glob("cr2res_*.py") if p.stem != "cr2res_recipe")
        raise SystemExit(f"Unknown recipe {name!r}; available: {available}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)()


def main(argv: list[str] | None = None) -> int:
    """Command line: ``<recipe> [--param=value ...] <sof>``, as for pyesorex. Returns 0 on success."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if args[0] == "--recipes":
        for p in sorted(RECIPES.glob("cr2res_*.py")):
            if p.stem != "cr2res_recipe":
                print(p.stem)
        return 0
    name, rest = args[0], args[1:]
    settings: dict[str, str] = {}
    sofs = []
    for item in rest:
        if item.startswith("--"):
            key, _, value = item[2:].partition("=")
            if key in ("msg-level", "log-level"):
                Msg.level = value.lower()
                continue
            settings[key] = value if _ else "True"
        else:
            sofs.append(item)
    if len(sofs) != 1:
        raise SystemExit(f"{name}: expected exactly one SOF file, got {sofs}")
    recipe = load_recipe(name)
    Msg.info(name, f"running with SOF {sofs[0]} and settings {settings}")
    products = recipe.run(FrameSet(sofs[0]), settings)
    for frame in products or []:
        Msg.info(name, f"product: {frame.file} [{frame.tag}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
