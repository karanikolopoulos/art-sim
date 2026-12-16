# Artist Similarity with Graph Neural Networks

A PyTorch Geometric reimplementation of [Artist Similarity with Graph Neural Networks](https://arxiv.org/abs/2107.14541) (ISMIR 2021) on the [OLGA](https://gitlab.com/fdlm/olga) dataset: 17,673 artists and 101,029 similarity relations.

## Layout

The repository is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) of three packages, one per
pipeline, with one lock:

- `feature/`: downloads OLGA, fetches the artist names and builds the graph and its splits into `data/`.
- `training/`: trains the embeddings on what `feature` built, with torch, PyG, Lightning and Hydra.
- `inference/`: serves the nearest artists by name over FastAPI, with numpy, pandas and mlflow, no torch.

The root installs all three and holds the dev tools. `uv run poe` lists all the tasks.

## Setup

```bash
uv sync # add --group notebooks for the notebooks
```

This installs the CUDA build of torch. Without a GPU, use the CPU build:

```bash
uv sync --all-packages --no-default-groups --group dev --group cpu
```

## Data

Training reads the processed data and never builds it, so run the stages first:

```bash
uv run poe data download   # OLGA files into data/raw
uv run poe data process    # graph and split tensors into data/processed
uv run poe data fetch      # artist names from MusicBrainz into data/artists.json
```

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

## Serving

A tracked run that beats every registered version on test nDCG is registered as `art-sim`.
Download a version from the server in `.env`, then serve it:

```bash
uv run poe pull-model 1   # into experiments/models/1
uv run poe serve 1        # on http://127.0.0.1:8000, interactive docs at /docs
```

```bash
curl "localhost:8000/similar?artist=Caribou&k=5"   # the 5 nearest artists of each artist with that name
curl localhost:8000/health                         # the served version and the run that trained it
curl localhost:8000/metrics                        # Prometheus metrics, with an unknown-artist counter
```

An unknown artist returns 404.

## Tests

```bash
uv run poe check   # lint, format and test, reporting every failure
uv run poe hooks   # the prek hooks on every file
```
