# Inference pipeline

Serves the nearest artists by name over FastAPI, with numpy, pandas and mlflow, no torch.
Commands run from the repository root.

A tracked run that beats every registered version on test nDCG is registered as `art-sim`, so the champion is the
version with the highest test nDCG.
Download a version from the server in `.env`, then serve it:

```bash
uv run poe model pull       # the champion, into inference/models/X
uv run poe model pull X     # or a given version
uv run poe serve X          # on http://127.0.0.1:8000, interactive docs at /docs
uv run poe model remove X   # delete the download, the registry keeps it
```

```bash
curl "localhost:8000/similar?artist=Caribou&k=5"   # the 5 nearest artists of each artist with that name
curl localhost:8000/health                         # the served version and the run that trained it
curl localhost:8000/metrics                        # Prometheus metrics, with an unknown-artist counter
```

An unknown artist returns 404.

## Docker

The image holds the API and one downloaded version, so a container needs no registry or Azure access. It installs only
this package, with no torch.

```bash
uv run poe image build X   # tagged art-sim:vX
uv run poe image try X     # start it, search once and stop it
docker run --rm -p 8000:8000 art-sim:vX
```

## Deployment

The API runs on Azure Container Apps. Everything above works without Azure.

The [Deploy workflow](../.github/workflows/deploy.yaml) is started by hand from the Actions tab. It builds an image with
the champion, tries it, and pushes it as `v<version>-<commit>`. It then points the `champion` tag, which the app runs, to
that image.

Container Apps downloads its image whenever a container starts, so the app picks up the new one the next time it wakes
from idle, or right after a restart.

A rollback points `champion` back to an image that is already in the registry, with nothing rebuilt:

```bash
uv run poe image promote v5-1a2b3c4   # needs az login, and REGISTRY in .env
```

The workflow expects this Azure setup:

- a container registry, and a container app running its `art-sim:champion` image
- an AzureML workspace with the registered models
- a managed identity that trusts this repository's `main` branch, with the roles AcrPush on the registry and Reader on
  the workspace

Its settings in the GitHub repository:

| Kind | Names |
|---|---|
| Variable | `REGISTRY` |
| Secret | `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `MLFLOW_TRACKING_URI` |
