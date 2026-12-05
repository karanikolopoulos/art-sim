import lightning as L


class BestScore(L.Callback):
    """Log the checkpointed metric's best value once training ends, as `<metric>_best`."""

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        checkpoint = trainer.checkpoint_callback
        metrics = {f"{checkpoint.monitor}_best": checkpoint.best_model_score.item()}

        for run_logger in trainer.loggers:
            run_logger.log_metrics(metrics, step=trainer.global_step)
