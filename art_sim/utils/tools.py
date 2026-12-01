import hashlib
import json
import logging
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

UNHASHED_TRAIN_FIELDS = ("resume", "num_workers", "filter_per_worker")


def setup_hydra() -> None:
    OmegaConf.register_new_resolver("get_run_name", get_run_name)


def get_run_name(model: DictConfig, train: DictConfig) -> str:
    blocks = model.front.num_blocks
    dropout = model.front.connection_dropout

    return f"blocks{blocks}_drop{dropout:g}_{_config_digest(model, train)}"


def _config_digest(model: DictConfig, train: DictConfig) -> str:
    """Eight hex characters that change whenever a setting affecting the result does."""
    train_fields = OmegaConf.to_container(train, resolve=True)
    for field in UNHASHED_TRAIN_FIELDS:
        train_fields.pop(field, None)

    settings = {"model": OmegaConf.to_container(model, resolve=True), "train": train_fields}
    serialized = json.dumps(settings, sort_keys=True).encode()

    return hashlib.sha1(serialized).hexdigest()[:8]


def get_last_checkpoint(log_dir: Path, resume: bool) -> str | None:
    """Return the checkpoint to resume from, or None to start fresh."""
    last_ckpt = log_dir / "last.ckpt"

    if not (resume and last_ckpt.exists()):
        return None

    logger.info("Resuming from %s", last_ckpt)

    return str(last_ckpt)
