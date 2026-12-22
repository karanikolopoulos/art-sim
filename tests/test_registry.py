from pathlib import Path

import mlflow

from art_sim.training.registry import register_if_better
from serving.registry import best_version


def test_only_a_run_that_beats_every_registered_version_is_registered(tmp_path: Path) -> None:
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())

    def train(score: float) -> int | None:
        with mlflow.start_run() as run:
            mlflow.log_metric("test/ndcg", score)
        version = register_if_better(run.info.run_id)
        return version and int(version.version)

    assert train(0.5) == 1
    assert train(0.4) is None
    assert train(0.6) == 2
    assert int(best_version().version) == 2
