# Inference pipeline

Serves the nearest artists by name over FastAPI, without torch.
Commands run from the repository root.

The champion is the registered version with the highest test nDCG.

```bash
uv run poe model pull       # the champion, into inference/models/X
uv run poe model pull X     # or a given version
uv run poe serve X          # on http://127.0.0.1:8000, interactive docs at /docs
uv run poe model remove X   # delete the download, the registry keeps it
```

```bash
curl "localhost:8000/similar?artist=Caribou&k=5"   # the 5 nearest artists of each artist with that name
curl localhost:8000/health                         # the served version and the run that trained it
curl localhost:8000/metrics                        # Prometheus metrics
```

## Docker

The image holds the API and one downloaded version, so a container needs no registry or Azure access.

```bash
uv run poe image build X   # tagged art-sim:vX
uv run poe image try X     # start it, search once and stop it
docker run --rm -p 8000:8000 art-sim:vX
```

## Deployment

The API runs on Azure Container Apps, from the image tagged `champion`.

The [Deploy workflow](../.github/workflows/deploy.yaml) builds an image with the champion, tries it, pushes it as
`v<version>-<commit>` and moves the `champion` tag to it. The app downloads the new image the next time it starts.

A rollback moves the tag back to an earlier image, with nothing rebuilt:

```bash
uv run poe image promote v5-1a2b3c4   # needs az login, and REGISTRY in .env
```

The workflow signs in with a managed identity, so GitHub stores no Azure password.
