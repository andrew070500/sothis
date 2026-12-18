from dataclasses import dataclass, field


@dataclass
class EnvironmentReport:
    """Result of the CRIRES_LM environment check: passed checks, warnings and errors. ``print()`` it for a summary."""
    passed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


    @property
    def valid(self):
        """True when no check failed."""
        return len(self.errors) == 0


    def add_pass(self, msg):
        """Record a passed check."""
        self.passed.append(msg)


    def add_warning(self, msg):
        """Record a warning."""
        self.warnings.append(msg)


    def add_error(self, msg):
        """Record a failed check."""
        self.errors.append(msg)


    def __str__(self):

        lines = []

        lines.append("")
        lines.append("CRIRES_LM Environment")
        lines.append("="*60)

        for x in self.passed:
            lines.append(f"✓ {x}")

        for x in self.warnings:
            lines.append(f"⚠ {x}")

        for x in self.errors:
            lines.append(f"✗ {x}")

        lines.append("")
        lines.append(
            f"Environment ready: {self.valid}"
        )
        
        if not self.valid:
            lines.append("")
            lines.append("Run:")
            lines.append("")
            lines.append("raw.setup()")
        
        lines.append("")

        return "\n".join(lines)