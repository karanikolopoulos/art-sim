import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from art_sim.utils.constants import ARTISTS, RAW

logger = logging.getLogger(__name__)

MODEL_CODE = Path(__file__).with_name("model.py")


def artist_table(graph: Data) -> pd.DataFrame:
    """One row per node, in olga.csv order, with its name and degree in the full graph.

    Example:
               musicbrainz_id                        name           degree
        12430  f59c5520-5f46-4d2c-b2c4-822eabf53419  Linkin Park    79
        13156  1c5efd53-d6b6-4d63-9d22-a15025cf5f07  Gojira         18
        14288  f040922a-5cee-4e3b-8d49-beba9a751f6b                 0
        15888  5182c1d9-c7d2-4dad-afa0-ccfeada921a8  Black Sabbath  41
    """
    olga = pd.read_csv(RAW / "olga.csv", usecols=["musicbrainz_id"])
    with ARTISTS.open() as f:
        artists = json.load(f)

    mbids = olga["musicbrainz_id"]
    names = {mbid: record["name"] for mbid, record in artists.items()}
    # the edge index holds both directions of every edge
    degree = torch.bincount(graph.edge_index[0], minlength=graph.num_nodes)

    return pd.DataFrame(
        {
            "musicbrainz_id": mbids,
            "name": mbids.map(names),  # missing artists have no name
            "degree": degree.numpy(),
        }
    )


def log_similarity_model(run_dir: Path, graph: Data) -> str:
    """Log the run's embeddings and artist table as a pyfunc named `model`, into the active MLflow run.

    Args:
        run_dir: The Hydra run directory holding embeddings.pt.
        graph: The full graph, for the artist degrees.

    Returns:
        The URI of the logged model.
    """
    embeddings = torch.load(run_dir / "embeddings.pt", weights_only=True).numpy()
    table = artist_table(graph)
    assert len(table) == len(embeddings)

    embeddings_path = run_dir / "embeddings.npy"
    artists_path = run_dir / "artists.csv"

    np.save(embeddings_path, embeddings)
    table.to_csv(artists_path, index=False)

    info = mlflow.pyfunc.log_model(
        artifact_path="model",
        python_model=str(MODEL_CODE),
        artifacts={
            "embeddings": str(embeddings_path),
            "artists": str(artists_path),
        },
    )

    logger.info("Model logged to %s", info.model_uri)
    return info.model_uri
