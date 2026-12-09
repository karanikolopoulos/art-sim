from collections.abc import Generator, Mapping
from contextlib import contextmanager

import mlflow
from mlflow import ActiveRun


@contextmanager
def mlflow_run(
    experiment_name: str,
    tracking_uri: str,
    run_name: str,
    run_id: str | None,
    tags: Mapping[str, str],
) -> Generator[ActiveRun]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_id=run_id, run_name=run_name, tags=tags) as run:
        yield run
