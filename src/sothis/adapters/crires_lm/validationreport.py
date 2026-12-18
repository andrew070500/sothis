from dataclasses import dataclass, field


@dataclass(slots=True)
class ValidationReport:
    """
    Result of a dataset validation.
    """

    passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """True when there are no errors."""
        return len(self.errors) == 0

    def add_pass(self, message):
        """Record a passed check."""
        self.passed.append(message)

    def add_warning(self, message):
        """Record a warning."""
        self.warnings.append(message)

    def add_error(self, message):
        """Record an error."""
        self.errors.append(message)
        
    def suggest_fix(self, message):
        """Record what ``fix()`` would do about a warning."""
        self.fixes.append(message)
        
                
    def __str__(self):
    
        lines = []
    
        lines.append("Validation Report")
        lines.append("=" * 60)
        lines.append("")
    
        for msg in self.passed:
            lines.append(f"✓ {msg}")
    
        for msg in self.warnings:
            lines.append(f"⚠ {msg}")
    
        for msg in self.errors:
            lines.append(f"✗ {msg}")
    
        lines.append("")
        lines.append(f"Dataset valid: {self.valid}")
        
        if not self.errors: 
            if any(
                "Odd number" in w
                or "Multiple science targets" in w
                or "Multiple wavelength settings" in w
                for w in self.warnings
            ):
                for msg in self.fixes:
                    lines.append(f"⚠ {msg}")
    
        return "\n".join(lines)