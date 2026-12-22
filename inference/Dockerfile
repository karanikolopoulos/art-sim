FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /bin/uv
WORKDIR /app

COPY uv.lock pyproject.toml ./
COPY inference/pyproject.toml inference/
COPY inference/serving inference/serving
RUN uv sync --frozen --no-dev --no-cache --package inference

# last, so a new model rebuilds only this layer
ARG MODEL_DIR MODEL_VERSION
COPY ${MODEL_DIR} model
ENV MODEL_DIR=model MODEL_VERSION=${MODEL_VERSION}

USER nobody
CMD [".venv/bin/uvicorn", "serving.app:app", "--host", "0.0.0.0"]
