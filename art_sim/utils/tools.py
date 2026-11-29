import hashlib
import json
import logging
from pathlib import Path

import torch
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


def dump_scores(metrics: dict[str, float], log_dir: Path) -> None:
    """Write the test metrics to scores.json."""
    scores_path = log_dir / "scores.json"
    with scores_path.open("w") as f:
        json.dump(metrics, f, indent=4)

    logger.info("Test scores written to %s", scores_path)


def dump_embeddings(batches: list[tuple[torch.Tensor, torch.Tensor]], log_dir: Path) -> None:
    """Write one embedding per artist to embeddings.pt, in dataset node order."""
    node_ids = torch.cat([ids for ids, _ in batches])
    embeddings = torch.cat([embedding for _, embedding in batches])

    ordered = torch.empty_like(embeddings)
    ordered[node_ids] = embeddings

    embeddings_path = log_dir / "embeddings.pt"
    torch.save(ordered, embeddings_path)

    logger.info("Embeddings %s written to %s", tuple(ordered.shape), embeddings_path)
