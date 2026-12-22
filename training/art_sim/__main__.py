import logging
from pathlib import Path

import hydra
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import DictConfig

from art_sim.utils.constants import CONFIG_DIR
from art_sim.utils.logger import log_warnings
from art_sim.utils.tools import get_last_checkpoint, setup_hydra

logger = logging.getLogger(__name__)

load_dotenv()
setup_hydra()
log_warnings()


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(config: DictConfig) -> None:
    # imported here, so `--cfg` composes and prints the config without loading torch
    from art_sim.data.datamodule import ArtistDataModule
    from art_sim.models.model import Model
    from art_sim.training.trainer import setup_torch, setup_trainer

    setup_torch(config.train.seed)

    with instantiate(config.mlflow):
        model = Model(config)
        datamodule = ArtistDataModule(config)
        trainer = setup_trainer(config)
        run_dir = Path(trainer.default_root_dir)

        logger.info("Training %s", run_dir.name)
        trainer.fit(model, datamodule=datamodule, ckpt_path=get_last_checkpoint(run_dir, config.runtime.resume))

        logger.info("Testing best checkpoint")
        trainer.test(model, datamodule=datamodule, ckpt_path="best")

        logger.info("Exporting embeddings")
        trainer.predict(model, datamodule=datamodule, ckpt_path="best", return_predictions=False)

    logger.info("Logs: %s", run_dir)


if __name__ == "__main__":
    main()
