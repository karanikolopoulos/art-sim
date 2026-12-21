from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
ARTISTS = DATA / "artists.json"
# the folder uploaded to Hugging Face
SCRAPED = DATA / "huggingface" / "artists.json"

# https://gitlab.com/fdlm/olga, pinned to the commit that published the graph
OLGA_URL = "https://gitlab.com/fdlm/olga/-/raw/{commit}/{name}"
OLGA_COMMIT = "f59f097"

# https://huggingface.co/datasets/chriskara/olga-musicbrainz, scraped with `data scrape`
ARTISTS_URL = "https://huggingface.co/datasets/chriskara/olga-musicbrainz/resolve/{commit}/artists.json"
ARTISTS_COMMIT = "637c31c2c81afc0ced0e8dbd0ab448dfebf48281"

RAW_FILES = (
    "olga.csv",
    "acousticbrainz.npy",
    "artist_connections.npz",
    "train_mask.npz",
    "val_mask.npz",
    "test_mask.npz",
)
PROCESSED_FILES = ("graph.pt", "splits.pt")

# seeds the random features of the ablation baseline
RANDOM_FEATURES_SEED = 2023


class PaperStats(Enum):
    no_of_artists = 17673
    no_of_relations = 101029
    mean_connections = 11.43
    quartiles = {"25": 3, "50": 7, "75": 16}  # noqa: RUF012
    top_10 = 1
    lower_10 = 27  # > at least
    splits = 14139, 1767, 1767
