import logging
import os
from pathlib import Path

import hydra
import lightning as L
import torch
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from art_sim.models.model import Model
from art_sim.trainer import setup_trainer
from art_sim.utils.constants import CONFIG_DIR
from art_sim.utils.dataloader import ArtistDataModule
from art_sim.utils.logger import log_warnings
from art_sim.utils.tools import dump_embeddings, dump_scores, get_last_checkpoint, setup_hydra

logger = logging.getLogger(__name__)

load_dotenv()
setup_hydra()
log_warnings()


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(config: DictConfig) -> None:
    L.seed_everything(config.train.seed, workers=True)
    torch.set_float32_matmul_precision(os.getenv("MATMUL_PRECISION", "highest"))

    output_dir = HydraConfig.get().runtime.output_dir
    log_dir = Path(output_dir).relative_to(Path.cwd())

    model = Model(config)
    datamodule = ArtistDataModule(config)
    trainer = setup_trainer(config, log_dir)

    logger.info("Training %s", log_dir.name)
    trainer.fit(model, datamodule=datamodule, ckpt_path=get_last_checkpoint(log_dir, config.train.resume))

    logger.info("Testing best checkpoint")
    (metrics,) = trainer.test(model, datamodule=datamodule, ckpt_path="best")
    dump_scores(metrics, log_dir)

    logger.info("Exporting embeddings")
    dump_embeddings(trainer.predict(model, datamodule=datamodule, ckpt_path="best"), log_dir)

    logger.info("Logs: %s", log_dir)


if __name__ == "__main__":
    main()
