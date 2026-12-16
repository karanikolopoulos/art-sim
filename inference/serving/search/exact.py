from collections.abc import Sequence

import numpy as np


class ExactSearch:
    """Brute-force Euclidean search over every row."""

    def __init__(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings
        self.squared_norms = (embeddings**2).sum(axis=1)

    def search(self, vector: np.ndarray, k: int, exclude: Sequence[int] = ()) -> tuple[np.ndarray, np.ndarray]:
        squared = self.squared_norms + vector @ vector - 2 * (self.embeddings @ vector)
        distances = np.sqrt(np.maximum(squared, 0))
        distances[list(exclude)] = np.inf

        k = min(k, len(distances) - len(exclude))
        rows = np.argpartition(distances, k - 1)[:k]
        rows = rows[np.argsort(distances[rows])]
        return rows, distances[rows]
