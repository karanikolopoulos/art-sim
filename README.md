# Artist Similarity with Graph Neural Networks

A PyTorch Geometric reimplementation of [Artist Similarity with Graph Neural Networks](https://arxiv.org/abs/2107.14541) (ISMIR 2021) on the [OLGA](https://gitlab.com/fdlm/olga) dataset: 17,673 artists and 101,029 similarity relations.

## Setup

```bash
uv sync # add --group notebooks for the notebooks
```

This installs the CUDA build of torch. Without a GPU, use the CPU build:

```bash
uv sync --no-default-groups --group dev --group cpu
```

## Data

The OLGA files are downloaded and processed on first use. Each stage can also run on its own:

```bash
uv run art-sim-data download   # OLGA files into data/raw
uv run art-sim-data process    # graph and split tensors into data/processed
uv run art-sim-data fetch      # artist names from MusicBrainz into data/artists.json
```

## Training

The config is `conf/config.yaml`, and any value can be overridden with [Hydra](https://hydra.cc):

```bash
uv run art-sim
uv run art-sim -m model.front.num_blocks=0,1,2,3   # sweep
```

Each run writes its checkpoints, metrics, test scores and embeddings to `experiments/<features>/<run_name>/`.

## Tracking

Every run is also logged to MLflow, at the server `MLFLOW_TRACKING_URI` names in `.env` (see `.env.example`).
Start the local server before training (separate environment):

```bash
uvx mlflow@3.18.0 server --backend-store-uri sqlite:///mlflow.db --artifacts-destination mlartifacts
```

Without `MLFLOW_TRACKING_URI`, runs go to `mlruns/`.

## Tests

```bash
uv run pytest
```
