from __future__ import annotations
from pathlib import Path
from sothis.adapters.environment import Environment
from .environmentreport import EnvironmentReport
from textwrap import dedent
import platform


import os
import sys
import shutil
import subprocess


class CRIRESLMEnvironment(Environment):
    """
    Prepare the runtime environment required by CRIRES_LM.
    """

    def __init__(self):
        """Locate the bundled CRIRES_LM workflow and its recipes."""
        self.workflow = Path(__file__).parent / "workflow"
        self.recipes = self.workflow / "recipes"
        
        
    # ---------------------------------------------------------
    # Check
    # ---------------------------------------------------------

    def check(self):
        """Check everything the CRIRES_LM reduction needs and print the report.

        Workflow files, esorex, the cr2res and molecfit recipes, the molecfit
        backend for this platform and the CRIRES_LM Python recipes (run by
        SOTHIS's own runner, or by pyesorex with ``SOTHIS_USE_PYESOREX=1``).
        Also sets ``PYESOREX_PLUGIN_DIR``. Returns an :class:`EnvironmentReport`.
        """
        report = EnvironmentReport()

        self._check_workflow(report)

        self._check_esorex(report)

        self._check_cr2res(report)
        
        self._check_molecfit(report)
        
        self._check_molecfit_backend(report)

        self._configure_plugins(report)

        self._check_pyesorex(report)

        self._check_pyesorex_recipes(report)

        print(report)

        return report


    def _check_workflow(self, report):
        """Error if the bundled workflow folder is missing."""
        if not self.workflow.exists():
            report.add_error(
                "CRIRES_LM workflow files are missing."
            )

        else:
            report.add_pass(
                "CRIRES_LM workflow files are present."
            )

    def _check_esorex(self, report):
        """Error if esorex is not installed or does not run."""
        if shutil.which("esorex", path=self.runtime_env().get("PATH")):
            report.add_pass(
                "ESOrex available."
            )

        else:
            report.add_error(
                "ESOrex not found. Install ESO pipelines."
            )


    def _check_cr2res(self, report):
        """Error if esorex does not list the cr2res recipes."""
        result = subprocess.run(
            ["esorex", "--recipes"],
            capture_output=True,
            text=True,
        )

        if "cr2res" in result.stdout:
            report.add_pass(
                "CR2RES recipes available."
            )

        else:
            report.add_error(
                "CR2RES recipes not available."
            )


    def _check_molecfit(self, report):
        """Error if esorex does not list molecfit_model, molecfit_calctrans and molecfit_correct."""
        result = subprocess.run(
            ["esorex", "--recipes"],
            capture_output=True,
            text=True,
        )
        
        recipes = result.stdout
        
        required = [
            "molecfit_model",
            "molecfit_calctrans",
            "molecfit_correct",
        ]
        
        missing = [
            r for r in required
            if r not in recipes
        ]
        
        if missing:
            report.add_error(
                f"Missing MOLECFIT recipes: {missing}"
            )
        else:
            report.add_pass(
                "MOLECFIT recipes available."
            )
            
            
    def _check_molecfit_backend(self, report):
        """Check ``MOLECFIT_BACKEND`` (auto, native-patched, native, homebrew-clean,
        container) for this platform. On macOS ARM, plain native molecfit can hang
        with FIT_WLC=1, so auto uses the patched telluriccorr if built, else a
        podman/docker container.
        """
        backend = os.environ.get("MOLECFIT_BACKEND", "auto")

        macos_arm = (
            platform.system() == "Darwin"
            and platform.machine() == "arm64"
        )

        if backend not in {"auto", "native", "homebrew-clean", "container", "native-patched"}:
            report.add_error(
                f"Unknown MOLECFIT_BACKEND={backend!r}. "
                "Use one of: auto, native-patched, native, homebrew-clean, container."
            )
            return

        if not macos_arm:
            report.add_pass(
                f"MOLECFIT backend '{backend}' is allowed on this platform."
            )
            return

        if backend in {"native", "homebrew-clean"}:
            report.add_warning(
                f"MOLECFIT_BACKEND={backend} on macOS ARM may hang when "
                "FIT_WLC=1. This backend is useful for testing, but not "
                "recommended as the default."
            )
            return

        patched_lib = Path(__file__).parent / "molecfit_patched" / "lib" / "libtelluriccorr.1.dylib"
        if backend in {"auto", "native-patched"} and patched_lib.exists():
            report.add_pass(
                f"MOLECFIT backend: native Homebrew molecfit with the patched telluriccorr ({patched_lib.parent})."
            )
            return
        if backend == "native-patched":
            report.add_error(
                "MOLECFIT_BACKEND=native-patched, but the patched telluriccorr is missing. "
                "Run molecfit_patched/build_macos.sh."
            )
            return
        if backend in {"auto", "container"}:
            docker = shutil.which("podman") or shutil.which("docker")
            if docker is None:
                report.add_error(
                    "macOS ARM requires the Molecfit container backend for "
                    "reliable FIT_WLC=1 wavelength calibration, but docker "
                    "or podman was not found. Install Podman or Docker (see "                    "container/Containerfile), or explicitly set "
                    "MOLECFIT_BACKEND=homebrew-clean if you want to test the "
                    "native Homebrew backend."
                )
            else:
                report.add_pass(
                    f"MOLECFIT container backend available via {docker}."
                )


    def _configure_plugins(self, report):
        """Set ``PYESOREX_PLUGIN_DIR`` to the CRIRES_LM recipes plus the molecfit recipe folder."""
        if not self.recipes.exists():
            report.add_error(
                "CRIRES_LM recipes are missing."
            )
 
        else:
            report.add_pass(
                "CRIRES_LM recipes found."
            )
 
        plugin_dirs = [str(self.recipes)]
 
        molecfit_dir = self._find_molecfit_recipe_dir()
        if molecfit_dir:
            plugin_dirs.append(molecfit_dir)
        elif self._use_pyesorex():
            report.add_error(
                "Could not locate the MOLECFIT recipe directory. "
                "If it's installed via Homebrew, check 'brew --prefix esopipe-molecfit-recipes'. "
                "On machines without Homebrew (MacPorts/RPM/source-kit installs), set the "
                "MOLECFIT_RECIPE_DIR environment variable to the recipe directory manually. "
                "Only CRIRES_LM's own recipes will be visible to pyesorex until this is fixed."
            )
 
        os.environ["PYESOREX_PLUGIN_DIR"] = ":".join(plugin_dirs)
        
        if self._use_clean_homebrew_runtime():
            report.add_warning(
                "Using clean Homebrew runtime for ESO tools on macOS ARM."
            )
 
        print(
            "PYESOREX_PLUGIN_DIR =",
            os.environ["PYESOREX_PLUGIN_DIR"]
        )
 
 
    def _find_molecfit_recipe_dir(self):
        """
        Locate the directory where the MOLECFIT pipeline recipes were
        installed, without hardcoding a version number (which changes
        every time 'brew upgrade' pulls a new MOLECFIT release).
 
        Resolution order:
          1) MOLECFIT_RECIPE_DIR env var, if set - for machines without
             Homebrew (MacPorts/RPM/source-kit installs), or for anyone
             who just wants to point at a specific location explicitly.
          2) Homebrew, via 'brew --prefix' (portable across Homebrew's
             different install locations - Apple Silicon, Intel, Linux).
        """
 
        override = os.environ.get("MOLECFIT_RECIPE_DIR")
        if override:
            return override
 
        brew = shutil.which("brew")
 
        if brew is None:
            return None
 
        for formula in ("esopipe-molecfit-recipes", "esopipe-molecfit"):
 
            result = subprocess.run(
                [brew, "--prefix", formula],
                capture_output=True,
                text=True,
            )
 
            if result.returncode != 0:
                continue
 
            prefix = Path(result.stdout.strip())
            plugin_root = prefix / "lib" / "esopipes-plugins"
 
            if not plugin_root.exists():
                continue
 
            subdirs = sorted(d for d in plugin_root.iterdir() if d.is_dir())
 
            if len(subdirs) == 1:
                return str(subdirs[0])
 
            named = sorted(plugin_root.glob("molecfit-*"))
            if named:
                return str(named[-1])
 
            if subdirs:
                return str(subdirs[-1])
 
            return str(plugin_root)
 
        return None
 

    @staticmethod
    def _use_pyesorex():
        """True if ``SOTHIS_USE_PYESOREX`` asks for ESO's pyesorex instead of SOTHIS's recipe runner."""
        return os.environ.get("SOTHIS_USE_PYESOREX", "").lower() in ("1", "true", "yes")

    def _check_pyesorex(self, report):
        """Check the runner of the CRIRES_LM Python recipes (SOTHIS's own, or pyesorex if requested)."""
        if not self._use_pyesorex():
            report.add_pass(
                "CRIRES_LM Python recipes run with SOTHIS's runner (no pyesorex/pycpl needed)."
            )
            return

        if shutil.which("pyesorex", path=self.runtime_env().get("PATH")) is None:
            report.add_error("pyesorex is not installed.")
            return

        result = subprocess.run(["pyesorex", "--recipes"], capture_output=True, text=True)
        if result.returncode != 0:
            report.add_error("pyesorex failed to start.")
        else:
            report.add_pass("pyesorex is installed and it works.")

    def _check_pyesorex_recipes(self, report):
        """Error if the CRIRES_LM Python recipes cannot be listed by their runner."""
        if self._use_pyesorex():
            cmd = ["pyesorex", "--recipes"]
        else:
            cmd = [sys.executable, "-m", "sothis.adapters.crires_lm.pyrecipe", "--recipes"]
        result = subprocess.run(cmd, capture_output=True, text=True)

        required = [
            "cr2res_util_bpm_create_from_extract",
            "cr2res_util_bpm_create",
            "cr2res_util_combine_sky",
            "cr2res_util_slit_curv_sky",
            "cr2res_wave_molecfit_apply",
            "cr2res_wave_molecfit_prepare",
        ]
        missing = [r for r in required if r not in result.stdout.split()]
        if missing:
            report.add_error(f"CRIRES_LM recipes are not loaded: {missing}")
        else:
            report.add_pass("CRIRES_LM Python recipes are all available.")


    # ---------------------------------------------------------
    # Set env for molecfit 
    # --------------------------------------------------------- 


    def runtime_env(self):
        """
        Return the environment used to run external ESO tools.

        On macOS Apple Silicon, use a sanitized Homebrew-first environment.
        This avoids accidentally mixing Homebrew ESO tools with MacPorts
        binaries/libraries, which can trigger molecfit_model hangs with
        FIT_WLC=1.
        """
        env = os.environ.copy()

        if self._use_clean_homebrew_runtime():
            clean_env = {
                "HOME": os.environ.get("HOME", str(Path.home())),
                "USER": os.environ.get("USER", ""),
                "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
                "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }

            for key in ("LANG", "LC_ALL", "LC_CTYPE"):
                if key in os.environ:
                    clean_env[key] = os.environ[key]

            env = clean_env

        if "PYESOREX_PLUGIN_DIR" in os.environ:
            env["PYESOREX_PLUGIN_DIR"] = os.environ["PYESOREX_PLUGIN_DIR"]

        return env

    def _use_clean_homebrew_runtime(self):
        """
        Use the clean Homebrew runtime only on macOS ARM when Homebrew's
        lblrtm is available. This keeps Linux and other installations unchanged.
        """
        if platform.system() != "Darwin":
            return False

        if platform.machine() != "arm64":
            return False

        homebrew_lblrtm = Path("/opt/homebrew/bin/lblrtm")
        homebrew_esorex = Path("/opt/homebrew/bin/esorex")

        return homebrew_lblrtm.exists() and homebrew_esorex.exists()

    def _run(self, cmd, **kwargs):
        """
        Run an external command using the CRIRES_LM runtime environment.
        """
        return subprocess.run(
            cmd,
            env=self.runtime_env(),
            **kwargs,
        )

    def run_molecfit_model(self, rc_file, sof_file, cwd=None):
        """
        Run molecfit_model using the controlled CRIRES_LM runtime environment.
        This should be used instead of calling plain 'esorex' directly.
        """
        rc_file = Path(rc_file)
        sof_file = Path(sof_file)

        return self._run(
            [
                "esorex",
                f"--recipe-config={rc_file}",
                "molecfit_model",
                str(sof_file),
            ],
            cwd=cwd,
            capture_output=True,
            text=True,
        )

    # ---------------------------------------------------------
    # Help 
    # ---------------------------------------------------------

    def help(self, report=None):
        """Run :meth:`check` (unless a report is given) and print install instructions for whatever is missing."""
        if report is None:
            report = self.check()

        print("CRIRES_LM setup assistant")
        print("="*60)
        print(dedent("""
        This assistant diagnoses the external software required by the
        CRIRES_LM adapter and suggests installation instructions for any
        missing components.
        """))
        print("-"*60)

        errors = " ".join(report.errors)

        if "ESOrex not found" in errors:

            self._help_esorex()

        if "CR2RES recipes not available" in errors:

            self.help_esorex_recipes()

        if "pyesorex is not installed" in errors or "pyesorex failed to start" in errors:

            self._help_pyesorex()

        if "CRIRES_LM recipes are not loaded" in errors:

            self._help_pyesorex_recipes()

        if "MOLECFIT" in errors:

            self._help_molecfit()



    def _help_esorex(self):
        """Print how to install esorex."""
        print(dedent("""
        ESOrex is missing.

        ESOrex is normally installed together with an ESO instrument pipeline
        (which also provides CPL and, in this case, the CR2RES recipes), so
        installing it via the CR2RES pipeline kit below (see the CR2RES recipes
        section) will typically resolve this automatically.

        """))


    def help_esorex_recipes(self):
        """Print how to install the cr2res and molecfit esorex recipes."""
        print(dedent("""
        CR2RES recipes are missing.

        The CR2RES recipes are distributed together with ESOrex, CPL and their
        dependencies as part of the CR2RES pipeline kit. Installing the pipeline
        kit (rather than the recipes alone) is the recommended approach, since
        it guarantees a compatible combination of ESOrex/CPL/CR2RES versions.

        Current public release: CR2RES pipeline recipes 1.6.11
        
        Install using ONE of the following methods.:


        Homebrew (macOS or Linux) - recommended:
        --------------------------------------------------------------------------

               brew tap eso/pipelines
               brew install eso/pipelines/esopipe-cr2re

           (Add '-demo' to the formula name, i.e. esopipe-cr2re-demo, if you
           also want the demo/test data - this can be a multi-gigabyte download.)

        MacPorts (macOS 12-15) or RPM (Fedora 38-41, CentOS 7):
        --------------------------------------------------------------------------

           These repositories bundle CPL, ESOrex, the CR2RES recipes, the
           EsoReflex workflow and demo data together. See:
               MacPorts: https://www.eso.org/sci/software/pipelines/installation/macports.html
               RPM:      https://www.eso.org/sci/software/pipelines/installation/rpm.html

        All-in-one installer script (any Linux/macOS, no package manager
        required) - this downloads and builds CFITSIO, CPL, ESOrex, Gasgano
        and the CR2RES recipes together:
        --------------------------------------------------------------------------

               curl -O https://ftp.eso.org/pub/dfs/pipelines/instruments/cr2res/cr2re-kit-1.6.11-5.tar.gz
               tar xzf cr2re-kit-1.6.11-5.tar.gz
               cd cr2re-kit-1.6.11-5
               ./install_pipeline

           The script will prompt for an installation directory and print the
           PATH / CPLDIR environment variables you need to set afterwards.

        Full details and the current release version can always be found on the
        official CR2RES pipeline page:
        https://www.eso.org/sci/software/pipelines/cr2res/

        After installation, verify the recipes are visible with:

               esorex --recipes | grep cr2res

        """))


    def _help_pyesorex(self):
        """Print how to install pyesorex."""
        print(dedent("""
        pyesorex is missing.

        pyesorex is not published on the public PyPI index.
        Install using ONE of the following methods.:

        Homebrew (macOS or Linux) - recommended:
        --------------------------------------------------------------------------

               brew tap eso/pipelines
               brew install eso/pipelines/pyesorex

        MacPorts (macOS 12-15):
        --------------------------------------------------------------------------

               sudo port install py-pyesorex

           (or a specific Python version, e.g. 'sudo port install py312-pyesorex',
           then 'sudo port select --set pyesorex py312-pyesorex' to make it the
           default 'pyesorex' command.)

        RPM (Fedora 40-43):
        --------------------------------------------------------------------------

               sudo dnf install python3-pycpl python3-pyesorex

        pip, from ESO's package index (requires a working CPL installation
        and a C++17 compiler, since this builds PyCPL/PyEsoRex from source):
        --------------------------------------------------------------------------

               export CPLDIR=<path to your CPL installation>
               export LD_LIBRARY_PATH=$CPLDIR/lib64:$CPLDIR/lib:$LD_LIBRARY_PATH   # Linux
               # export DYLD_LIBRARY_PATH=$CPLDIR/lib:$DYLD_LIBRARY_PATH          # macOS

               python3 -m pip install --extra-index-url \\
                   https://ftp.eso.org/pub/dfs/pipelines/libraries pycpl pyesorex

           Full instructions (including how to build CPL first, if needed):
           https://www.eso.org/sci/software/pycpl/pycpl-site/user/installation.html

        Verify with:

               pyesorex --version

        """))


    def _find_pyesorex_interpreter(self):
        """
        Return the path to the Python interpreter that the installed
        'pyesorex' script actually runs on (its shebang target).

        This is often NOT the current Python / conda environment - e.g.
        Homebrew's pyesorex/pycpl formulas ship their own self-contained
        interpreter under the Cellar, isolated from conda entirely. This
        caused exactly the "recipes fail to import silently" issue we
        debugged: third-party packages installed in a conda env are
        invisible to that bundled interpreter.
        """

        pyesorex_path = shutil.which("pyesorex")

        if pyesorex_path is None:
            return None

        try:
            with open(pyesorex_path) as f:
                first_line = f.readline().strip()
        except OSError:
            return None

        if first_line.startswith("#!"):
            return first_line[2:].strip()

        return None


    def _help_pyesorex_recipes(self):
        """Print how to make pyesorex load the CRIRES_LM recipes."""
        interpreter = self._find_pyesorex_interpreter()
        interpreter_display = interpreter or "<pyesorex not found on PATH>"

        print(dedent(f"""
        pyesorex is installed, but not all of CRIRES_LM's custom recipes
        loaded. This has two independent, unrelated causes - check both:

        1) PYESOREX_PLUGIN_DIR not pointing at the recipes directory
        --------------------------------------------------------------------------

           This is generally NOT the case when using SOTHIS, since the shell
           variable PYESOREX_PLUGIN_DIR is automatically set to the recipes'
           folder. But, if the user modifies the folder structure or the download 
           it's incomplete, this might be the case. Please, check in the output
           of raw.reduce() if "PYESOREX_PLUGIN_DIR =/path/to/recipes" it's
           actually pointing at the recipes folder, and if all the files are there.
           
           1.a) If the path is correct and the recipes are all there, go to the 
                next point.
           
           1.b) If some recipes are missing from the folder, reinstall SOTHIS.
           
           1.c) If the path is wrong, either change your folder structure or modify
                'self.workflow' and 'self.recipes' in '/src/sothis/adapters/crires_lm/environment.py'
         

        2) A recipe file fails to import due to a missing Python package
        --------------------------------------------------------------------------

           pyesorex silently skips any recipe file that raises an error on
           import, UNLESS you set:

               export PYESOREX_DISPLAY_IMPORT_ERRORS=True
               pyesorex --recipes

           which will print the underlying traceback (e.g. ModuleNotFoundError).

           Importantly, pyesorex may be running on a DIFFERENT Python
           interpreter than your project's own environment - e.g. Homebrew's
           pyesorex ships its own self-contained interpreter, so packages
           installed in a conda/venv environment are invisible to it. The
           interpreter actually running pyesorex on this machine right now:

               {interpreter_display}

           To reproduce an import failure directly against that interpreter:

               {interpreter_display} -c "
               import sys
               sys.path.insert(0, '{self.recipes}')
               import <recipe_module_name>   # e.g. cr2res_util_slit_curv_sky
               "

           CRIRES_LM's custom recipes require:

               astropy>=5.2.2
               matplotlib>=3.3.4
               numpy>=1.24.3
               pandas>=1.1.5
               scikit-image>=0.18.1
               scipy>=1.6.0
               tqdm>=4.65.0

           Install them directly into pyesorex's interpreter:

               {interpreter_display} -m pip install \\
                   "astropy>=5.2.2" "matplotlib>=3.3.4" "numpy>=1.24.3" \\
                   "pandas>=1.1.5" "scikit-image>=0.18.1" "scipy>=1.6.0" \\
                   "tqdm>=4.65.0"

           Note: if pyesorex was installed via Homebrew, this interpreter
           lives inside Homebrew's Cellar and will be reset the next time
           'brew upgrade pyesorex' / 'brew upgrade pycpl' runs - these
           packages will need reinstalling after any such upgrade. For a
           setup that survives upgrades, consider installing pyesorex
           itself into this project's own conda/venv environment instead
           (see the pip-based install option in the pyesorex section above).

        """))


    def _help_molecfit(self):
        """Print how to install molecfit and choose a backend."""
        print(dedent("""
        MOLECFIT recipes are missing (molecfit_model, molecfit_calctrans,
        molecfit_correct).
        
        Install the recipes using ONE of the following methods.:

        Homebrew (macOS or Linux) - recommended:
        --------------------------------------------------------------------------

               brew tap eso/pipelines
               brew install eso/pipelines/esopipe-molecfit

           (Add '-demo' for the demo data package: esopipe-molecfit-demo.)

        MacPorts (macOS 12-15) or RPM (Fedora 38-41, CentOS 7):
        --------------------------------------------------------------------------

           Same repositories used for ESOrex/CR2RES above provide a MOLECFIT
           package (the RPM/MacPorts package is commonly named
           'esopipe-molecfit-all'). See:
               MacPorts: https://www.eso.org/sci/software/pipelines/installation/macports.html
               RPM:      https://www.eso.org/sci/software/pipelines/installation/rpm.html

        All-in-one installer script (mirrors the CR2RES kit approach):
        --------------------------------------------------------------------------

           Retrieve the MOLECFIT pipeline kit from the official page below (the
           exact tarball name changes with each release, e.g.
           molecfit-kit-<version>.tar.gz), unpack it and run its
           './install_pipeline' script, following the same procedure shown for
           CR2RES above.

        Full details and the current release version can always be found on the
        official MOLECFIT pipeline page:
        https://www.eso.org/sci/software/pipelines/molecfit/molecfit-pipe-recipes.html

        After installation, make sure the MOLECFIT 'bin' directory is on your
        PATH, then verify with:

               molecfit_model --version

        """))