import mlflow

from serving.model import SimilarArtists

mlflow.models.set_model(SimilarArtists())
