import mlflow
from mlflow.entities.model_registry import ModelVersion

MODEL_NAME = "art-sim"


def test_ndcg(run_id: str) -> float:
    return mlflow.MlflowClient().get_run(run_id).data.metrics["test/ndcg"]


def best_version() -> ModelVersion | None:
    """The registered version whose run has the highest test nDCG."""
    versions = mlflow.MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")
    return max(versions, key=lambda version: test_ndcg(version.run_id), default=None)


if __name__ == "__main__":
    if (champion := best_version()) is None:
        raise SystemExit(f"No registered {MODEL_NAME} version at {mlflow.get_tracking_uri()}")

    print(champion.version)
