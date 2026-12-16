from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("string", "name"), ColSpec("long", "k")]),
    outputs=Schema(
        [
            ColSpec("string", "query"),
            ColSpec("string", "artist"),
            ColSpec("long", "rank"),
            ColSpec("string", "musicbrainz_id"),
            ColSpec("string", "name"),
            ColSpec("double", "distance"),
        ]
    ),
)
