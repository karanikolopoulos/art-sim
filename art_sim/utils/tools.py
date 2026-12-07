import hashlib
import json
import logging
from pathlib import Path

from mlflow.utils.git_utils import get_git_commit
from mlflow.utils.mlflow_tags import MLFLOW_GIT_COMMIT
from omegaconf import DictConfig, OmegaConf

from art_sim.data import OLGA_COMMIT
from art_sim.data.dataset import PROCESSED_FILES
from art_sim.utils.constants import PROCESSED, ROOT

logger = logging.getLogger(__name__)


def setup_hydra() -> None:
    OmegaConf.register_new_resolver("get_run_name", get_run_name, replace=True)
    OmegaConf.register_new_resolver("get_tags", get_tags, replace=True)


def get_run_name(model: DictConfig, train: DictConfig) -> str:
    blocks = model.front.num_blocks
    dropout = model.front.connection_dropout

    return f"blocks{blocks}_drop{dropout:g}_{config_digest(model, train)}"


def config_digest(model: DictConfig, train: DictConfig) -> str:
    """Eight hex characters that change whenever a setting affecting the result does."""
    settings = {
        "model": OmegaConf.to_container(model, resolve=True),
        "train": OmegaConf.to_container(train, resolve=True),
    }
    serialized = json.dumps(settings, sort_keys=True).encode()

    return hashlib.sha1(serialized).hexdigest()[:8]


def get_tags(model: DictConfig, train: DictConfig) -> dict[str, str | None]:
    return {
        "config_digest": config_digest(model, train),
        "olga_commit": OLGA_COMMIT,
        # MLflow looks for the commit next to the entry point (gitignored)
        MLFLOW_GIT_COMMIT: get_git_commit(str(ROOT)),
    }


def data_digest(processed_dir: Path | str = PROCESSED) -> str:
    """Eight hex characters that change whenever the processed files do."""
    digest = hashlib.sha256()
    for name in PROCESSED_FILES:
        with (Path(processed_dir) / name).open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())

    return digest.hexdigest()[:8]


def get_last_checkpoint(log_dir: Path, resume: bool) -> str | None:
    """Return the checkpoint to resume from, or None to start fresh."""
    last_ckpt = log_dir / "last.ckpt"

    if not (resume and last_ckpt.exists()):
        return None

    logger.info("Resuming from %s", last_ckpt)

    return str(last_ckpt)
