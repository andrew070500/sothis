from __future__ import annotations

from abc import ABC, abstractmethod


class Adapter(ABC):
    """
    Abstract interface for all reduction adapters.

    An Adapter connects SOTHIS to an external reduction package
    (e.g. CRIRES_LM, pycrires, or future instrument-specific
    pipelines).

    Every adapter must implement methods for

    - validating a dataset,
    - fixing common dataset issues,
    - performing the data reduction.
    """

    name = "adapter"

    @abstractmethod
    def validate(self, dataset):
        """Validate a RawDataset."""
        ...

    @abstractmethod
    def fix(self, dataset, **kwargs):
        """Return a corrected RawDataset."""
        ...

    @abstractmethod
    def reduce(self, dataset, **kwargs):
        """Reduce a RawDataset."""
        ...