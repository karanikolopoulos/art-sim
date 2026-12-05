import mlflow
import pandas as pd

from art_sim.utils.constants import MLFLOW_EXPERIMENT


def load_run_scores(experiment: str = MLFLOW_EXPERIMENT) -> pd.DataFrame:
    """One row per tested run of the MLflow experiment, with the settings swept over and its test scores."""
    runs = mlflow.search_runs(experiment_names=[experiment]).dropna(subset=["metrics.test/ndcg"])

    return pd.DataFrame(
        {
            "run": runs["tags.mlflow.runName"],
            "features": runs["params.model/features"],
            "num_blocks": runs["params.model/front/num_blocks"].astype(int),
            "connection_dropout": runs["params.model/front/connection_dropout"].astype(float),
            "num_neighbors": runs["params.train/num_neighbors"].astype(int),
            "batch_size": runs["params.train/batch_size"].astype(int),
            "ndcg": runs["metrics.test/ndcg"],
            "mrr": runs["metrics.test/mrr"],
        }
    ).reset_index(drop=True)
