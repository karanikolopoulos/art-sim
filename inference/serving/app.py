import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Annotated

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

UNKNOWN_ARTISTS = Counter(
    name="similar_unknown_artists",
    documentation="Requests for an artist the model doesn't know",
)


class Neighbour(BaseModel):
    rank: int
    musicbrainz_id: str
    name: str | None = Field(description="Null for the few artists without a MusicBrainz name")
    distance: float = Field(description="Euclidean distance between the two artists' embeddings")


class Match(BaseModel):
    """The neighbours of one artist with the queried name."""

    artist: str = Field(description="MusicBrainz id of the matched artist; a shared name matches several")
    neighbours: list[Neighbour]


class Similar(BaseModel):
    query: str
    matches: list[Match]


class Health(BaseModel):
    status: str
    model_version: str | None
    run_id: str | None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    app.state.model = mlflow.pyfunc.load_model(os.environ["MODEL_DIR"])
    yield


app = FastAPI(title="Artist similarity", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"])  # any page can call this public, read-only API
Instrumentator().instrument(app).expose(app, include_in_schema=False)


@app.get("/similar")
def similar(
    request: Request,
    artist: Annotated[str, Query(min_length=1, description="Artist name, in any case")],
    k: Annotated[int, Query(ge=1, le=100, description="Neighbours per matching artist")] = 10,
) -> Similar:
    """The k nearest artists of every artist with this name, closest first."""
    rows = request.app.state.model.predict(pd.DataFrame({"name": [artist], "k": [k]}))
    if rows.empty:
        UNKNOWN_ARTISTS.inc()
        raise HTTPException(status_code=404, detail=f"Unknown artist: {artist}")

    rows = rows.astype(object).where(rows.notna(), None)
    matches = [
        Match(artist=mbid, neighbours=group[list(Neighbour.model_fields)].to_dict("records"))
        for mbid, group in rows.groupby("artist", sort=False)
    ]
    return Similar(query=artist, matches=matches)


@app.get("/health")
def health(request: Request) -> Health:
    return Health(
        status="ok",
        model_version=os.getenv("MODEL_VERSION"),
        run_id=request.app.state.model.metadata.run_id,
    )
