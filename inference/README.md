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
