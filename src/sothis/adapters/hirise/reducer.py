"""``reduce: reducer: hirise``: HiRISE H-band nights with hipipe.

hipipe (https://gitlab.lam.fr/hirise/pipeline, MIT) is installed together
with SOTHIS, at the version pinned in pyproject.toml, and is called unmodified.
Layout of one night:

    <obs>/extr/hirise/raw/       links to the raw frames, ESO archive names
    <obs>/extr/hirise/config/    copy of the hipipe config.yml
    <obs>/extr/hirise/sky/       SkyCalc models (copied from ``sky``, else downloaded by hipipe)
    <obs>/extr/hirise/products/  hipipe products; the final FITS file is in export/
    <obs>/extr/.hirise_state/    one marker per finished step, as for the other reducers
    <obs>/star.dat, <obs>/postavg_planet_spectrum_bgsub[_anti]_nomodel_0.dat

Running again skips the finished steps, and resumes an interrupted night at the first
unfinished one. If the inputs changed (hipipe version, config.yml, parameters, frames,
calibrations, models), the night is reduced again from the start.

Nothing is guessed. hipipe needs a hand-written config.yml that says which frame
is star, companion or background, and the processed daily calibrations; both
have to be given. Options (top-level ``hirise:`` section; ``{night}`` is
replaced by the observation folder name):

    hirise:
      config: ~/hirise/{night}/config.yml
      calib:  ~/hirise/{night}/calib   # folder that holds final/ (or calib/)
      models: ~/Models/Spectra         # holds BT-NextGen/
      sky:    ~/hirise/{night}/sky     # optional
      parameters:                      # optional, hipipe ReductionParameters
        extract_window_star: 60

To use another hipipe than the installed one: ``hipipe:`` (a git checkout), ``commit:``
(refuse to run with another version) and ``python:`` (default: SOTHIS's own Python).
"""

from __future__ import annotations

import datetime
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from astropy.io import fits

from ...runner import StepFailed, require, run

log = logging.getLogger("sothis")

WORKER = Path(__file__).resolve().parent / "worker.py"
REQUIRED = ("config", "calib", "models")
KNOWN = {*REQUIRED, "hipipe", "commit", "python", "sky", "parameters"}


def options(cfg) -> dict:
    """The ``hirise:`` section of the config; StepFailed for unknown keys."""
    opts = dict((cfg.extra or {}).get("hirise") or {})
    unknown = sorted(set(opts) - KNOWN)
    if unknown:
        raise StepFailed(f"hirise: unknown option(s) {', '.join(unknown)}; known: {', '.join(sorted(KNOWN))}")
    return opts


def python_for(cfg) -> str:
    """Python interpreter that has hipipe's dependencies (default: SOTHIS's own)."""
    py = options(cfg).get("python")
    return str(Path(py).expanduser()) if py else sys.executable


def path_for(opts: dict, key: str, night: str) -> Path:
    """The path option ``key`` for one night."""
    if not opts.get(key):
        raise StepFailed(f"Set 'hirise: {key}:' in the config (see docs/configuration.md)")
    return Path(str(opts[key]).replace("{night}", night)).expanduser()


LFS = b"version https://git-lfs"
LFS_URL = "https://gitlab.lam.fr/hirise/pipeline.git/info/lfs"
# asks another Python where its hipipe is, without importing it
FIND = """
import base64, hashlib, importlib.metadata as m, json
d = m.distribution("hipipe")
changed = [str(f) for f in d.files or [] if f.suffix == ".py" and f.hash and base64.urlsafe_b64encode(
    hashlib.new(f.hash.mode, f.read_binary()).digest()).rstrip(b"=").decode() != f.hash.value]
print(json.dumps({"changed": changed, "root": str(d.locate_file("")), "origin": json.loads(d.read_text("direct_url.json") or "{}")}))
"""


def commit_of(hipipe: Path) -> str:
    """Commit of a hipipe checkout; StepFailed if it is not a clean git checkout."""
    def git(*args):
        out = subprocess.run(["git", "-C", str(hipipe), *args], capture_output=True, text=True)
        if out.returncode != 0:
            raise StepFailed(f"{hipipe} is not a git checkout of hipipe: {out.stderr.strip()}")
        return out.stdout.strip()
    sha = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no", "--", "hipipe"):
        raise StepFailed(f"The hipipe checkout {hipipe} has local changes; SOTHIS runs it unmodified only")
    if placeholders(hipipe):
        raise StepFailed(f"{placeholders(hipipe)[0]} is only a git-lfs placeholder; run 'git lfs pull' in {hipipe}")
    return sha


def placeholders(root: Path) -> list[Path]:
    """Data files of the hipipe under ``root`` that are git-lfs placeholders instead of the real file."""
    found = []
    for f in sorted((root / "hipipe" / "data").glob("*.fits")):
        with open(f, "rb") as fh:
            if fh.read(len(LFS)) == LFS:
                found.append(f)
    return found


def fetch_data(root: Path) -> None:
    """:func:`download_data`, one night at a time: nights that run in parallel wait for the first."""
    if not placeholders(root):
        return
    name = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    with open(Path(tempfile.gettempdir()) / f"sothis-hipipe-{os.getuid()}-{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        download_data(root)


def download_data(root: Path) -> None:
    """Fetch the large data files that pip leaves out of hipipe, with git-lfs, and check them.

    hipipe keeps them in git-lfs; pip may install small text files that name the real
    file's sha256 and size. ``git lfs smudge`` turns such a text into the real file."""
    todo = placeholders(root)
    if not todo:
        return
    if shutil.which("git-lfs") is None:
        raise StepFailed("hipipe's data files have to be downloaded once with git-lfs, which is not installed "
                         "(macOS: brew install git-lfs; Linux: package git-lfs; conda: conda install git-lfs)")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "init", "-q", tmp], check=True, capture_output=True)
        for f in todo:
            pointer = f.read_bytes()
            want = dict(line.split(" ", 1) for line in pointer.decode().splitlines() if " " in line)
            log.info("   downloading hipipe data file %s (%.1f MB, first use only)", f.name, int(want["size"]) / 1e6)
            out = subprocess.run(["git", "-c", f"lfs.url={LFS_URL}", "lfs", "smudge"], cwd=tmp, input=pointer,
                                 capture_output=True, env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "0"})
            if "sha256:" + hashlib.sha256(out.stdout).hexdigest() != want["oid"]:
                raise StepFailed(f"Could not download hipipe's data file {f.name}: "
                                 f"{out.stderr.decode(errors='replace').strip()[-300:] or 'wrong checksum'}")
            part = f.with_name(f"{f.name}.part")
            try:
                part.write_bytes(out.stdout)
                part.replace(f)
            except OSError as exc:
                raise StepFailed(f"Cannot write hipipe's data file in {f.parent}: {exc}") from exc
            finally:
                part.unlink(missing_ok=True)


def installed(cfg) -> tuple[Path, str] | None:
    """(folder, commit) of the hipipe installed in :func:`python_for`, or None if there is none."""
    try:
        out = subprocess.run([python_for(cfg), "-c", FIND], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    info = json.loads(out.stdout)
    if info["changed"]:
        raise StepFailed(f"The installed hipipe has local changes ({', '.join(info['changed'])}); "
                         "SOTHIS runs it unmodified only")
    return Path(info["root"]), info["origin"].get("vcs_info", {}).get("commit_id", "")


def pinned() -> str:
    """The hipipe requirement of the installed SOTHIS, e.g. ``hipipe @ git+https://...@<commit>`` ('' if unknown)."""
    try:
        wanted = importlib.metadata.requires("sothis") or []
    except importlib.metadata.PackageNotFoundError:
        return ""
    return next((w for w in wanted if w.startswith("hipipe") and "git+" in w), "")


def find_hipipe(cfg) -> tuple[Path, str]:
    """(folder to import hipipe from, commit): the ``hirise: hipipe:`` checkout, else the installed one."""
    opts = options(cfg)
    if opts.get("hipipe"):
        root = Path(str(opts["hipipe"])).expanduser()
        return root, commit_of(root)
    found = installed(cfg)
    if found is None:
        raise StepFailed(f"hipipe is not installed in {python_for(cfg)}; install SOTHIS again (pip install -e .)")
    root, sha = found
    if not sha:
        raise StepFailed(f"The hipipe in {root} was not installed from its git repository, so its version is "
                         "unknown; install SOTHIS again (pip install -e .)")
    pin = pinned()
    if pin and not opts.get("commit") and not opts.get("python") and not sha.startswith(pin.rpartition("@")[2]):
        # pip keeps an older hipipe when both have the same version number
        raise StepFailed(f"The installed hipipe is {sha[:8]}, not the version this SOTHIS was tested with. Update it "
                         f"with: pip install --force-reinstall --no-deps '{pin}'")
    fetch_data(root)
    return root, sha


def tools(cfg) -> dict[str, str | None]:
    """What the reducer needs: hipipe in its Python, pandas in SOTHIS's (None if not)."""
    pandas = importlib.util.find_spec("pandas")
    py = python_for(cfg)
    found = {f"pandas in {sys.executable}": pandas.origin if pandas else None, f"hipipe in {py}": None}
    own = options(cfg).get("hipipe")
    where = Path(str(own)).expanduser() if own else (installed(cfg) or (None,))[0]
    if where is None:
        return found
    code = "import sys; sys.argv[1] in sys.path or sys.path.insert(0, sys.argv[1]); import hipipe; print(hipipe.__file__)"
    try:
        out = subprocess.run([py, "-c", code, str(where)], capture_output=True, text=True, timeout=120,
                             env={**os.environ, "MPLBACKEND": "Agg"})
    except (OSError, subprocess.TimeoutExpired):
        return found
    if out.returncode == 0:
        found[f"hipipe in {py}"] = out.stdout.strip().splitlines()[-1]
    return found


def frames_in(config: Path) -> list[str]:
    """Raw frame names listed in a hipipe config.yml, in its order."""
    files = yaml.safe_load(config.read_text())["files"]
    names = []
    for obj in ("star", "companion"):
        for kind in ("object", "background"):
            for f in ((files.get(obj) or {}).get(kind) or []):
                names.append(f[0] if isinstance(f, list) else f)  # [name, offset] or name
    return names


def stage(source: Path, config: Path, work: Path) -> None:
    """Link the frames listed in ``config`` into ``work/raw`` and copy the config next to them."""
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for old in raw.iterdir():
        if not old.is_symlink():
            raise StepFailed(f"{old} is not a link made by SOTHIS; move it away first")
        old.unlink()
    names = list(dict.fromkeys(frames_in(config)))  # a background may serve star and companion
    missing = [n for n in names if not (source / n).exists()]
    if missing:
        raise StepFailed(f"{config} lists frames that are not in {source}: {', '.join(missing)}")
    for n in names:
        os.symlink((source / n).resolve(), raw / n)
    (work / "config").mkdir(exist_ok=True)
    shutil.copyfile(config, work / "config" / "config.yml")


def check_positions(source: Path, config: Path) -> None:
    """StepFailed if background frames were taken at more positions than their object frames.

    hipipe numbers the positions of the backgrounds from the highest down and then
    looks for backgrounds with the number of the object; with an extra position it
    stops with "Mixing several DIT values ... set()", which does not name the cause.
    """
    conf = yaml.safe_load(config.read_text())
    date = (conf.get("observation") or {}).get("date")
    new = isinstance(date, datetime.date) and date >= datetime.date(2025, 1, 15)
    key = "HIERARCH ESO SEQ RELOFFSETY" if new else "HIERARCH ESO INS1 FSEL ABSPOSY"  # as hipipe
    for obj in ("star", "companion"):
        files, where = conf["files"].get(obj) or {}, {}
        for kind in ("object", "background"):
            where[kind] = {}
            for name in files.get(kind) or []:
                if isinstance(name, list):  # position given by hand
                    continue
                try:
                    pos = round(float(fits.getheader(source / name)[key]), 1) + 0.0
                except (OSError, KeyError):
                    continue
                where[kind].setdefault(pos, []).append(name)
        if where["object"] and len(where["background"]) > len(where["object"]):
            seen = "; ".join(f"{pos:.1f}: {len(n)} frames from {n[0]}" for pos, n in sorted(where["background"].items()))
            raise StepFailed(f"{config}: the {obj} background frames were taken at {len(where['background'])} "
                             f"positions ({seen}) but the {obj} at {', '.join(f'{x:.1f}' for x in sorted(where['object']))}. "
                             "List only the backgrounds taken at the same position.")


def inputs_of(sha: str, opts: dict, paths: dict, raw: Path) -> dict[str, str]:
    """What a reduction depends on, as one short text per input, to notice changes between runs."""
    def files(folder: Path, names=None) -> str:
        found = [folder / n for n in names] if names is not None else sorted(folder.glob("**/*.fits"))
        text = "".join(f"{f}:{f.stat().st_size}:{f.stat().st_mtime_ns};" for f in found)
        return f"{folder} {hashlib.sha256(text.encode()).hexdigest()[:16]}"
    final = next(paths["calib"] / d for d in ("final", "calib") if (paths["calib"] / d).is_dir())
    return {"hipipe version": sha, "config.yml": hashlib.sha256(paths["config"].read_bytes()).hexdigest(),
            "parameters": json.dumps(opts.get("parameters") or {}, sort_keys=True),
            "raw frames": files(raw, sorted(set(frames_in(paths["config"])))), "calibrations": files(final),
            "models": str(paths["models"]), "sky": str(opts.get("sky") or "")}


def reduce(cfg, obs, dirs, info) -> None:
    """Reduce one night with hipipe and write star.dat and the planet spectra."""
    opts, night = options(cfg), dirs.name
    paths = {k: require(path_for(opts, k, night), f"Check 'hirise: {k}:' in the config.") for k in REQUIRED}
    if not any((paths["calib"] / d).is_dir() for d in ("final", "calib")):
        raise StepFailed(f"{paths['calib']} has no final/ or calib/ folder with the processed calibrations")
    if importlib.util.find_spec("pandas") is None:
        raise StepFailed(f"The hirise reducer needs pandas in {sys.executable} (pip install pandas)")
    hipipe, sha = find_hipipe(cfg)
    wanted = str(opts.get("commit") or "")
    if wanted and not sha.startswith(wanted):
        raise StepFailed(f"hipipe is at {sha[:8]} but the config asks for {wanted}")
    if obs.raw is None:
        raise StepFailed(f"{night}: give 'raw:' (the ESO download) to reduce it")

    work = dirs.extr / "hirise"
    state = dirs.extr / ".hirise_state"
    raw = require(obs.raw, "Set 'raw:' to the folder downloaded from the ESO archive.")
    if cfg.reduce.clean:
        for d in (state, work):  # only folders SOTHIS made
            if d.exists():
                log.info("Removing generated folder %s", d)
                shutil.rmtree(d)
    stage(raw, paths["config"], work)
    check_positions(obs.raw, paths["config"])
    inputs, seen = inputs_of(sha, opts, paths, raw), state / "inputs.json"
    if seen.exists():
        old = json.loads(seen.read_text())
        changed = [k for k in inputs if old.get(k) != inputs[k]]
        if changed:
            log.info("   changed since the last run: %s; reducing the night from the start", ", ".join(changed))
            shutil.rmtree(state)
    state.mkdir(parents=True, exist_ok=True)
    seen.write_text(json.dumps(inputs, indent=1))
    total = int((state / "total").read_text()) if (state / "total").exists() else 0
    if total and len(list(state.glob("*.done"))) >= total and (dirs.root / "star.dat").exists():
        log.info("   all %d steps already done, skipping (use --clean to redo)", total)
        return
    if opts.get("sky"):
        sky = require(path_for(opts, "sky", night), "Check 'hirise: sky:' in the config.")
        shutil.copytree(sky, work / "sky", dirs_exist_ok=True)
    log.info("   hipipe %s, calibrations %s", sha[:8], paths["calib"])
    run([python_for(cfg), str(WORKER), "--hipipe", str(hipipe), "--workdir", str(work),
         "--calib", str(paths["calib"]), "--models", str(paths["models"]),
         "--product-list", str(work / "product.txt"), "--state", str(state),
         "--parameters", json.dumps(opts.get("parameters") or {})],
        cwd=work, logfile=dirs.reduction_log,
        env={"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"}, what="hipipe")
    # converted in SOTHIS's own Python: the last digits depend on the numpy build
    product = Path((work / "product.txt").read_text())
    run([sys.executable, str(WORKER), "--product", str(product), "--outdir", str(dirs.root),
         "--state", str(state)],
        cwd=work, logfile=dirs.reduction_log, what="hipipe product conversion")
