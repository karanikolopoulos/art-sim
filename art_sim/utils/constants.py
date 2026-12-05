from enum import Enum
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = ROOT / "conf"
# DATA is the PyG dataset root, so raw/ and processed/ are its own
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"

ARTISTS = DATA / "artists.json"

EXPERIMENTS = ROOT / "experiments"

MLFLOW_EXPERIMENT = "art-sim"


class PaperStats(Enum):
    no_of_artists = 17673
    no_of_relations = 101029
    mean_connections = 11.43
    quartiles = {"25": 3, "50": 7, "75": 16}  # noqa: RUF012
    top_10 = 1
    lower_10 = 27  # > at least
    splits = 14139, 1767, 1767
