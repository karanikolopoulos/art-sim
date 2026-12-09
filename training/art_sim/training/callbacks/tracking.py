from pathlib import Path

import lightning as L
import mlflow

from art_sim.training.export import log_similarity_model
from art_sim.training.registry import register_if_better
from art_sim.utils.tools import data_digest


class Tracking(L.Callback):
    """Log the best checkpointed score, and when an MLflow run is open, the data digest, the servable model and the gate."""

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if mlflow.active_run():
            mlflow.set_tag("data_digest", data_digest())

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        checkpoint = trainer.checkpoint_callback
        metrics = {f"{checkpoint.monitor}_best": checkpoint.best_model_score.item()}

        for run_logger in trainer.loggers:
            run_logger.log_metrics(metrics, step=trainer.global_step)

    def on_predict_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if run := mlflow.active_run():
            log_similarity_model(Path(trainer.default_root_dir), trainer.datamodule.graph)
            register_if_better(run.info.run_id)
