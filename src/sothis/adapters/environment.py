from __future__ import annotations

from abc import ABC, abstractmethod


class Environment(ABC):
    """Interface for checking that the external tools of a reducer are installed."""

    @abstractmethod
    def check(self):
        """Check the installation and return a report."""
        ...
