# Artist Similarity with Graph Neural Networks

A PyTorch Geometric reimplementation of [Artist Similarity with Graph Neural Networks](https://arxiv.org/abs/2107.14541) (ISMIR 2021) on the [OLGA](https://gitlab.com/fdlm/olga) dataset: 17,673 artists and 101,029 similarity relations. \
Available at <https://chriskara-art-sim.static.hf.space>.

<p align="center">
  <a href="https://chriskara-art-sim.static.hf.space"><img src="assets/web-page.png" alt="The artists most similar to Black Sabbath, on a map and as a list" width="100%"></a>
</p>

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Architecture: the feature, training and inference pipelines, and the Azure services between them" width="100%">
</p>

The repository is a [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) of three packages, one per
pipeline, with one lock:

- [feature/](feature/README.md): the data pipeline, its DVC stages and the Azure remote.
- [training/](training/README.md): training options, sweeps and MLflow tracking.
- [inference/](inference/README.md): the API, its Docker image and its deployment.

The champion is the registered model with the highest test nDCG.

## Setup

```bash
uv sync                                                              # CUDA build
uv sync --all-packages --no-default-groups --group dev --group cpu   # CPU build
```

Tracking and pulling models read `MLFLOW_TRACKING_URI` from `.env`:

```bash
cp .env.example .env
```

## Usage

```bash
uv run poe data             # download the data and build the graph
uv run poe mlflow           # tracking server, in its own terminal
uv run poe train --mlflow   # train, and register the best model
uv run poe model pull       # download the champion, printing its version X
uv run poe serve X          # serve it on http://127.0.0.1:8000
```

`uv run poe` lists all the tasks.

## Tests

```bash
uv run poe check   # lint, format and test, reporting every failure
uv run poe hooks   # the prek hooks on every file
```
