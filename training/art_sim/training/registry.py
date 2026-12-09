import logging

import mlflow
from mlflow.entities.model_registry import ModelVersion

logger = logging.getLogger(__name__)

MODEL_NAME = "art-sim"


def test_ndcg(run_id: str) -> float:
    return mlflow.MlflowClient().get_run(run_id).data.metrics["test/ndcg"]


def best_version() -> ModelVersion | None:
    """The registered version whose run has the highest test nDCG."""
    versions = mlflow.MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
    return max(versions, key=lambda version: test_ndcg(version.run_id), default=None)


def register_if_better(run_id: str) -> ModelVersion | None:
    """Register the run's model when its test nDCG beats every registered version."""
    score = test_ndcg(run_id)
    best = best_version()

    if best and score <= test_ndcg(best.run_id):
        logger.info("test/ndcg %.4f does not beat v%s, not registered", score, best.version)
        return None

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    logger.info("Registered %s v%s with test/ndcg %.4f", MODEL_NAME, version.version, score)
    return version
