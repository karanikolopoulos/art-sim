from collections.abc import Sequence
from typing import Protocol

import numpy as np


class VectorSearch(Protocol):
    """Finds the rows nearest to a vector."""

    def search(self, vector: np.ndarray, k: int, exclude: Sequence[int] = ()) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest rows and their distances, closest first, leaving out the rows in `exclude`."""
        ...
