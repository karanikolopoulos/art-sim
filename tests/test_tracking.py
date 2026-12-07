from pathlib import Path

import mlflow
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from lightning.pytorch.loggers import MLFlowLogger

from art_sim.training.trainer import setup_loggers
from art_sim.utils.constants import CONFIG_DIR
from art_sim.utils.tools import setup_hydra


def test_the_logger_writes_into_the_job_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())

    setup_hydra()
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        config = compose(config_name="config", overrides=["mlflow=enabled"])

    with instantiate(config.mlflow) as run:
        (mlflow_logger,) = [log for log in setup_loggers(config, tmp_path) if isinstance(log, MLFlowLogger)]

    assert mlflow_logger.run_id == run.info.run_id
    assert "olga_commit" in mlflow.get_run(run.info.run_id).data.tags
