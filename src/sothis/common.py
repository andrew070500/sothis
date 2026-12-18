"""Repository paths. ``DATA`` is the default data folder of :class:`CRIRESLMAdapter` when no ``data_dir`` is given (the sothis CLI always passes the project folder)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

DATA = ROOT / "data"
