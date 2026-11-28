import argparse
import logging
from collections.abc import Sequence

import pandas as pd

from art_sim.data.dataset import RAW_FILES, NodeEmbeddingsDataset
from art_sim.data.musicbrainz import ArtistRetriever, MusicBrainzClient
from art_sim.utils.constants import PROCESSED, RAW
from art_sim.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def _require_raw(*names: str) -> None:
    """Exit with a hint to run `download` if any of `names` is missing from data/raw."""
    missing = [name for name in names if not (RAW / name).exists()]
    if not missing:
        return

    raise SystemExit(f"Missing from {RAW}: {', '.join(missing)}\nRun: python -m art_sim.data download")


def download() -> None:
    """Fetch the OLGA files from GitLab into data/raw."""
    NodeEmbeddingsDataset.download_raw()
    logger.info("Raw files in %s", RAW)


def process() -> None:
    """Build the graph and the split tensors into data/processed."""
    _require_raw(*RAW_FILES)
    NodeEmbeddingsDataset.build_splits()
    logger.info("Processed files in %s", PROCESSED)


def fetch(limit: int | None = None, rate_limit: float = 1.0) -> None:
    """Look up artist names on MusicBrainz.

    Args:
        limit: Fetch only the first N artists (100 at a time).
        rate_limit: Minimum seconds between requests.
    """
    _require_raw("olga.csv")

    mbids = pd.read_csv(RAW / "olga.csv").musicbrainz_id
    if limit:
        mbids = mbids.head(limit)

    ArtistRetriever(MusicBrainzClient(rate_limit=rate_limit)).run(mbids)


def main(argv: Sequence[str] | None = None) -> None:
    setup_logging()

    parser = argparse.ArgumentParser(prog="python -m art_sim.data", description="Drive a single data stage.")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help=download.__doc__)
    commands.add_parser("process", help=process.__doc__)

    fetch_parser = commands.add_parser("fetch", help="Look up artist names on MusicBrainz.")
    fetch_parser.add_argument("--limit", type=int, default=None, help="fetch only the first N artists")
    fetch_parser.add_argument("--rate-limit", type=float, default=1.0, help="minimum seconds between requests")

    args = parser.parse_args(argv)

    match args.command:
        case "download":
            download()
        case "process":
            process()
        case "fetch":
            fetch(limit=args.limit, rate_limit=args.rate_limit)
