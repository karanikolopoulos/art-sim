# Training pipeline

Trains the embeddings on what [feature](../feature/README.md) built, with torch, PyG, Lightning and Hydra.
Commands run from the repository root.

## Training

The config is `training/conf/config.yaml`. The common settings are options, and any other value can be overridden
with [Hydra](https://hydra.cc).\
`uv run poe --help train` for the training options:

```text
Named arguments:
  --features          Node features [choices: 'acousticbrainz', 'random']
  --epochs            Maximum epochs
  --batch-size        Batch size
  --lr                Learning rate
  --mlflow            Track the run in MLflow (MLFLOW_TRACKING_URI in .env)
  --resume            Continue from the run directory's last checkpoint
  --run-id            MLflow run to continue, with --mlflow --resume
  -m, --multirun      Sweep over comma-separated values
  overrides           Other Hydra overrides
```

```bash
uv run poe train
uv run poe train --epochs 10 --lr 0.001 --features random
uv run poe train -m model.front.num_blocks=0,1,2,3   # sweep
uv run poe digest train.epochs=10                    # the run name a config gets, ending in its digest
```

Each run writes its checkpoints, metrics, test scores and embeddings to `experiments/<features>/<run_name>/`.

## Tracking

MLflow is off by default. Start the local server in its own environment and terminal:

```bash
uv run poe mlflow   # MLflow 3.18.0 over experiments/mlflow/ on port 5000; `poe --help mlflow` lists the options
```

Then train with tracking on:

```bash
uv run poe train --mlflow
```

`MLFLOW_TRACKING_URI` in `.env` names the server (see `.env.example`), training stops at startup without it.
A tracked run records the settings that affect the result, its metrics, the git and OLGA commits, a digest of the
data it trained on, its checkpoints, and the servable `model`.
To continue an interrupted run in the same MLflow run:

```bash
uv run poe train --mlflow --resume --run-id <run id>
```

To track into an AzureML workspace instead, set `MLFLOW_TRACKING_URI` to the workspace's MLflow tracking URI
(on its Overview page) and sign in with the [Azure CLI](https://learn.microsoft.com/cli/azure/):

```bash
az login
uv run poe train --mlflow
```
