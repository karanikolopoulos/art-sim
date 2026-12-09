import logging
from typing import Any

from hydra.core.utils import JobReturn
from hydra.experimental.callback import Callback as HydraCallback
from hydra.types import TaskFunction
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class JobLogger(HydraCallback):
    """Log when a Hydra job starts and how it ends."""

    def on_job_start(self, config: DictConfig, *, task_function: TaskFunction, **kwargs: Any) -> None:
        logger.info("Starting %s", config.run_name)

    def on_job_end(self, config: DictConfig, job_return: JobReturn, **kwargs: Any) -> None:
        logger.info("Finished %s, %s", config.run_name, job_return.status.name.lower())
