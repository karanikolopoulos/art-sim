import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel, PythonModelContext

from serving.search import ExactSearch, VectorSearch

OUTPUT_COLUMNS = ["query", "artist", "rank", "musicbrainz_id", "name", "distance"]


def normalise(name: str) -> str:
    return name.strip().casefold()


class ArtistIndex:
    """The artists, looked up by name, and a search over their embeddings."""

    def __init__(self, embeddings: np.ndarray, artists: pd.DataFrame, vectors: VectorSearch | None = None) -> None:
        self.embeddings = embeddings
        self.vectors = vectors or ExactSearch(embeddings)
        self.ids = artists["musicbrainz_id"].to_numpy()
        self.names = artists["name"].to_numpy()
        self.rows = artists.groupby(artists["name"].map(normalise, na_action="ignore")).groups

    def __getitem__(self, name: str) -> list[int]:
        """The rows of every artist with this name."""
        return list(self.rows.get(normalise(name), []))

    def nearest(self, query: str, row: int, k: int) -> pd.DataFrame:
        """The k artists nearest to `row`, closest first."""
        rows, distances = self.vectors.search(self.embeddings[row], k, exclude=[row])

        return pd.DataFrame(
            {
                "query": query,
                "artist": self.ids[row],
                "rank": np.arange(1, len(rows) + 1),
                "musicbrainz_id": self.ids[rows],
                "name": self.names[rows],
                "distance": distances.astype(float),
            }
        )

    def similar(self, name: str, k: int) -> list[pd.DataFrame]:
        """The k nearest artists of every artist with this name."""
        return [self.nearest(name, row, k) for row in self[name]]


class SimilarArtists(PythonModel):
    """Nearest neighbours by Euclidean distance, queried by artist name."""

    def load_context(self, context: PythonModelContext) -> None:
        self.index = ArtistIndex(
            np.load(context.artifacts["embeddings"]),
            pd.read_csv(context.artifacts["artists"], keep_default_na=False, na_values=[""]),
        )

    def predict(self, context: PythonModelContext, model_input: pd.DataFrame) -> pd.DataFrame:
        queries = model_input[["name", "k"]].itertuples(index=False)

        results = []
        for name, k in queries:
            results += self.index.similar(name, int(k))

        if not results:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        return pd.concat(results, ignore_index=True)
