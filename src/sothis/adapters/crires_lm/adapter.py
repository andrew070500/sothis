from sothis.adapters.adapter import Adapter
from .validator import CRIRESLMValidator
from .environment import CRIRESLMEnvironment
from sothis.common import DATA
from pathlib import Path


import sys, subprocess, re

class CRIRESLMAdapter(Adapter):
    """Reduces a raw CRIRES+ L/M night with the CRIRES_LM workflow (esorex, cr2res, molecfit).

        raw = RawDataset("<ESO download>").set_adapter(CRIRESLMAdapter(data_dir="<project>"))
        raw.validate(); raw.reduce()

    ``reduce`` writes ``<data_dir>/<date>_<setting>/raw`` (sorted frames),
    ``extr/`` (products and ``reduce_cals.sh``) and ``reduction.log``.
    """
    name = "crires_lm"

    def __init__(
        self,
        overwrite=False,
        parallel=False,
        data_dir=None,
    ):

        self.overwrite = overwrite
        self.parallel = parallel
        # Where <night>/raw and <night>/extr are written (default: <repo>/data).
        # Use a path without spaces: molecfit cannot unpack GDAS profiles
        # into a TMP_PATH that contains spaces.
        self.data_dir = Path(data_dir).expanduser() if data_dir else DATA

        self.validator = CRIRESLMValidator()
        self.environment = CRIRESLMEnvironment()
        
    
    def validate(self, dataset):
        """Validate the dataset (see :meth:`CRIRESLMValidator.validate`)."""
        return self.validator.validate(dataset)        
    
    
    def fix(self, dataset, **kwargs):
        """Return a repaired copy of the dataset (see :meth:`CRIRESLMValidator.fix`)."""
        return self.validator.fix(dataset, **kwargs)

        
    def reduce(self, dataset, **kwargs):
        """Validate (and fix, if there are warnings), check the
        environment, sort the raw frames, write ``reduce_cals.sh`` and run it.
        Raises RuntimeError if validation fails.
        """
        report = self.validate(dataset)
    
        if not report.valid:
            raise RuntimeError(
                "Dataset did not pass validation."
            )
        if report.warnings:
            print("")
            print("Dataset has some warnings")
            dataset = self.fix(dataset)
    
        print("")
        print("Preparing CRIRES_LM reduction...")
        
        self.environment.check()

        dataset.path = self._sort_files(dataset)
                        
        dataset.path = self._prepare_pipeline(dataset)
        
        self._run_pipeline(dataset)

        
    def help(self, dataset, **kwargs):
        """Print installation help for the external tools."""
        self.environment.help()
    

    def _sort_files(self, dataset):
        """Copy the frames listed in the ESO XML files into ``<data_dir>/<name>/raw``; returns that folder."""
        from sothis.adapters.crires_lm.workflow.src.sort_files import sort_files
    
        print("Sorting raw files...")
    
        output = self.data_dir / dataset.name
    
        return sort_files(
            dataset,
            output
        )
    
    
    def _prepare_pipeline(self, dataset):
        """Write the SOF files and ``reduce_cals.sh`` into ``../extr``; returns the extr folder."""
        from sothis.adapters.crires_lm.workflow.src.make_calibration_sofs_patched import make_calibration_sofs
        
        print("Preparing pipeline...")
        
        output_directory = str(dataset.path / "../extr")
    
        make_calibration_sofs(
            wl_setting=dataset.setting,
            rawdir=str(dataset.path),
            outdir=output_directory,
            target=dataset.target,
            exposure_time=dataset.exp_time,
            overwrite=True,  # restartable: finished stages stay skipped
        )
        
        return Path(output_directory)
    
    
    def _run_pipeline(self, dataset):
        """Run ``reduce_cals.sh``, echo and log its output to ``reduction.log``; on failure print a summary of errors and warnings and exit."""
        print("Running CRIRES_LM reduction...")
    
        script = dataset.path / "reduce_cals.sh"
    
        if not script.exists():
            raise FileNotFoundError(
                f"Reduction script not found: {script}"
            )
    
    
        log_file = dataset.path / "../reduction.log"
        
    
        with open(log_file, "w") as log:
    
            process = subprocess.Popen(
                ["bash", str(script)],
                cwd=dataset.path,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
    
            for line in process.stdout:
                print(line, end="")
                log.write(line)
    
    
            return_code = process.wait()
    
        
            if return_code != 0:
                print(
                    f"""
                CRIRES_LM reduction failed.
                
                See:
                {log_file}
                """
                )
                errors, warnings = self.summarize_log(log_file)
                
                if errors:
                    print("\nErrors:")
                    for e in errors:
                        print(f"  • {e}")
                
                if warnings:
                    print("\nWarnings:")
                    for w in warnings:
                        print(f"  • {w}")
                        
                quit()
        
        print("CRIRES_LM reduction completed.")
        
        
    def summarize_log(self, logfile):
        """Unique ``[ ERROR ]`` and ``[ WARNING ]`` messages of a reduction log, as two sorted lists."""
        errors = set()
        warnings = set()
    
        with open(logfile) as f:
            for line in f:
    
                if "[ ERROR ]" in line:
                    msg = re.sub(r".*\[ ERROR \]\s*", "", line).strip()
                    errors.add(msg)
    
                elif "[WARNING]" in line or "[ WARNING ]" in line:
                    msg = re.sub(r".*\[ ?WARNING ?\]\s*", "", line).strip()
                    warnings.add(msg)
    
        return sorted(errors), sorted(warnings)
        
        