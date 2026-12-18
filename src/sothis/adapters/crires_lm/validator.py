from sothis.adapters.crires_lm import ValidationReport

def _ask_choice(prompt, n):
    """Ask once for a number between 1 and ``n``; raise ValueError on anything else (no retry loop)."""
    answer = input(prompt).strip()
    if not answer.isdigit() or not 1 <= int(answer) <= n:
        raise ValueError(f"Invalid selection {answer!r}: expected a number from 1 to {n}.")
    return int(answer)


class CRIRESLMValidator:

    
    # ---------------------------------------------------------
    # Validate
    # ---------------------------------------------------------
    
    """Checks a raw CRIRES+ L/M night before reduction (``validate``) and repairs what it can (``fix``)."""
    def validate(self, dataset):
        """Check a RawDataset and print the report.

        Errors (reduction impossible): no flats, darks or science frames, a missing
        nod position, no darks for the flat DIT. Warnings: odd A/B nod counts,
        several flat NDITs/exposure times, several dark DITs/NDITs, darks without the
        flat NDIT (an error with ``policy.STRICT_DARK_NDIT``), several targets or
        wavelength settings. Returns a :class:`ValidationReport`.
        """
        report = ValidationReport()
    
        # Dataset completeness
        self._check_flats(dataset, report)
        self._check_darks(dataset, report)
        self._check_science(dataset, report)
        A, B = self._check_nodding_positions(dataset, report)
    
        # Sequence consistency
        self._check_abba(report, A, B)
    
        # Calibration consistency
        self._check_flat_settings(dataset, report)
        self._check_dark_matches_flats(dataset, report)
    
        # Scientific consistency
        self._check_target(dataset, report)
        self._check_setting(dataset, report)
        
        # Suggest fix (if necessary)
        self._check_fix(dataset, report)
        
        print(report)
            
        return report
    
    
    
    def _check_flats(self, dataset, report):
        """Error if there are no flat fields."""
        flats = [
            f for f in dataset
            if f.is_flat
        ]
    
        if len(flats) == 0:
    
            report.add_error("Missing flat fields.")
    
        else:
    
            report.add_pass(
                f"Found {len(flats)} flat fields."
            )
            
    def _check_darks(self, dataset, report):
        """Error if there are no dark frames."""
        darks = [f for f in dataset if f.is_dark]
    
        if not darks:
            report.add_error("Missing dark frames.")
        else:
            report.add_pass(f"Found {len(darks)} dark frames.")
            
            
    def _check_science(self, dataset, report):
        """Error if there are no science frames."""
        science = [f for f in dataset if f.is_science]
    
        if not science:
            report.add_error("No science frames found.")
        else:
            report.add_pass(f"Found {len(science)} science frames.")
            
            
    def _check_nodding_positions(self, dataset, report):
        """Error if nod position A or B is missing; returns the A and B frames."""
        A = [f for f in dataset if f.nod_position == "A"]
        B = [f for f in dataset if f.nod_position == "B"]
        
        if not A:
            report.add_error("Missing nodding position A.")
        
        if not B:
            report.add_error("Missing nodding position B.")
            
        else:
            report.add_pass(f"Found {len(A)} nodding position A and {len(B)} nodding position B.")
            
        return A, B
        
    
    def _check_abba(self, report, A, B):
        """Warn if the number of A or B nods is odd, or if A and B differ."""
        problems = False
        if len(A) % 2 != 0:
            report.add_warning("Odd number of A nods.")
            problems = True

        if len(B) % 2 != 0:
            report.add_warning("Odd number of B nods.")
            problems = True

        if A and B and len(A) != len(B):
            report.add_warning(
                f"Unequal number of nods: {len(A)} A and {len(B)} B "
                "(pairwise A-B subtraction needs the same number)."
            )
            problems = True

        if not problems:
            report.add_pass("Even and equal nodding positions A and B.")


    def _check_flat_settings(self, dataset, report):
        """Warn if the flats have several NDITs or exposure times."""
        flats = [f for f in dataset if f.is_flat]
        
        ndits = {
            f.ndit
            for f in flats
            }
        
        exp_times = {
            f.exp_time
            for f in flats
            }
        
        
        if len(ndits) > 1:
            report.add_warning(
                "Multiple NDITs in flat files"
            )
    
        if len(exp_times) > 1:
            report.add_warning(
                "Multiple exposure times in flat files"
            )  

        else:
            report.add_pass("One singular NDIT and exposure time")   

            
    def _check_dark_matches_flats(self, dataset, report):
        """Check that darks exist for every flat DIT (error) and NDIT (warning, or error with STRICT_DARK_NDIT)."""
        flats = [f for f in dataset if f.is_flat]
        darks = [f for f in dataset if f.is_dark]
    
        dit_flat = {
            f.dit
            for f in flats
            }
                
        dit_dark = {
            f.dit
            for f in darks
            }            
                
        missing = dit_flat - dit_dark
        
        if missing:
            report.add_error(
                f"No darks found for flat DIT(s): {sorted(missing)}"
            )
        else:
            report.add_pass("Matching darks found for all flat DITs.")
            
        
        if len(dit_dark) > 1:
            report.add_warning(
                "Multiple DITs found for darks file"
                )
            
        ndit_flat = {
            f.ndit
            for f in flats
            }
                
        ndit_dark = {
            f.ndit
            for f in darks
            }            
                
        missing = ndit_flat - ndit_dark
        
        if missing:
            from .policy import STRICT_DARK_NDIT
            message = f"No darks found for flat NDIT(s): {sorted(missing)}"
            if STRICT_DARK_NDIT:
                report.add_error(message)
            else:
                report.add_warning(
                    message + " (darks with the flat DIT are used; "
                    "set policy.STRICT_DARK_NDIT=True to reject them)"
                )
        else:
            report.add_pass("Matching darks found for all flat NDITs.")
            
        
        if len(ndit_dark) > 1:
            report.add_warning(
                "Multiple NDITs found for darks file"
                )
            
        
            
    def _check_target(self, dataset, report):
        """Warn if the science frames have several targets."""
        targets = {
            f.target
            for f in dataset
            if f.is_science
        }
        
        if  len(targets) > 1:
            report.add_warning(
                "Multiple science targets detected."
            )  

        else:
            report.add_pass("Single science target.")
     
        
    def _check_setting(self, dataset, report):
        """Warn if the science frames have several wavelength settings."""
        settings = {
            f.wave_setting
            for f in dataset
            if f.is_science
        }
        
        if  len(settings) > 1:
            report.add_warning(
                "Multiple wavelength settings detected."
            ) 
        else:
            report.add_pass("One single wavelength setting.")   


    def _check_fix(self, dataset, report):
        """Suggest ``RawDataset.fix()`` when there is any warning."""
        if report.warnings:
            report.suggest_fix("Fix the dataset before reducing it: run RawDataset.fix()")
                 
            
    # ---------------------------------------------------------
    # Fix
    # ---------------------------------------------------------
    
    
    def fix(self, dataset, **kwargs):
        """Return a repaired copy of the dataset (the original is not changed).

        Drops the last A and/or B nod if their count is odd, asks which target and
        wavelength setting to keep if there are several, and removes darks that do
        not match the flat DIT (or NDIT with STRICT_DARK_NDIT). Prints what it did.
        """
        from copy import deepcopy
        fixed = deepcopy(dataset)
        
        print("")
        print("Fixing the dataset...")
        
        actions = []
            
        self._fix_abba(fixed, actions)
    
        self._fix_target(fixed, actions)
    
        self._fix_setting(fixed, actions)
        
        self._fix_dark_selection(fixed, actions)
        
        print("\n".join(actions))
    
        return fixed
            

    def _fix_abba(self, dataset, actions):
        """Make the A and B nod counts equal and even by dropping the latest extra frames.

        Files are in time order (sorted by name), so the frames removed are the
        last ones of the night that have no partner for pairwise subtraction.
        """
        science_A = [f for f in dataset.files if f.nod_position == "A"]
        science_B = [f for f in dataset.files if f.nod_position == "B"]

        keep = min(len(science_A), len(science_B))
        keep -= keep % 2

        for label, frames in (("A", science_A), ("B", science_B)):
            extra = frames[keep:]
            for f in extra:
                dataset.files.remove(f)
            if extra:
                names = ", ".join(f.path.name for f in extra)
                actions.append(
                    f"Removed the last {len(extra)} {label} nod(s) so A and B pair up "
                    f"({keep} each): {names}"
                )

        return actions


    def _fix_target(self, dataset, actions):
        """Ask once which science target to keep when there are several, and drop the others."""
        targets = sorted({
            f.target
            for f in dataset
            if f.is_science
        })
        
        if len(targets) <= 1:
            return
        
        else:
            for i, target in enumerate(targets):
                print(f"[{i+1}]: {target}\n")                
            
            choice = _ask_choice("Select target: ", len(targets))


            selected = targets[int(choice)-1]
            dataset.files = [
                f
                for f in dataset.files
                if (not f.is_science) or f.target == selected
            ]
            actions.append("One target selected.")
            
        return actions
        
        
    def _fix_setting(self, dataset, actions):
        """Ask once which wavelength setting to keep when there are several, and drop the others."""
        settings = sorted({
            f.wave_setting
            for f in dataset
            if f.is_science
        })
        
        if len(settings) <= 1:
            return
        
        else:
            for i, setting in enumerate(settings):
                print(f"[{i+1}]: {setting}\n")                
            
            choice = _ask_choice("Select wavelength setting: ", len(settings))


            selected = settings[int(choice)-1]
            dataset.files = [
                f
                for f in dataset.files
                if (not f.is_science) or f.wave_setting == selected
            ]
            actions.append("One wavelength setting selected.")
            
        return actions
    
    
    def _fix_dark_selection(self, dataset, actions):
        """Remove darks whose DIT (or, with STRICT_DARK_NDIT, NDIT) matches no flat."""
        flats = [f for f in dataset if f.is_flat]
        darks = [f for f in dataset if f.is_dark]

        dit_flat = {
            f.dit
            for f in flats
            }
        
        ndit_flat = {
            f.ndit
            for f in flats
            }
        
        
        before = len([f for f in dataset if f.is_dark])

        from .policy import STRICT_DARK_NDIT

        masked_darks = [
            f for f in darks
            if f.dit not in dit_flat or
            (STRICT_DARK_NDIT and f.ndit not in ndit_flat)
        ]

        kept_other_ndit = [
            f for f in darks
            if f not in masked_darks and f.ndit not in ndit_flat
        ]
        if kept_other_ndit:
            actions.append(
                f"Warning: kept {len(kept_other_ndit)} dark frame(s) with the "
                f"flat DIT but a different NDIT (STRICT_DARK_NDIT=False)."
            )
                        
        dataset.files = [
            f for f in dataset.files
            if f not in masked_darks
        ]   
        
        after = len([f for f in dataset if f.is_dark])
        
        if before != after:
            actions.append(
                f"Removed {before-after} unmatched dark frame(s)."
            )    
        
        