# syntax=docker/dockerfile:1
# Voice Desk with the speech extra (Silero VAD, faster-whisper, Piper). The speech models are
# not in the image: `voice-desk serve` fetches whatever is missing into the models volume on
# first start (VOICE_DESK_FETCH_MODELS=1), and starts with the stand-in engines if it cannot.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# The dependencies first, so a change to the code does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra speech --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra speech --no-editable

RUN useradd --create-home --uid 10001 desk \
    && mkdir -p /app/models /app/data \
    && chown desk:desk /app/models /app/data
USER desk

ENV PATH="/app/.venv/bin:$PATH" \
    VOICE_DESK_HOST=0.0.0.0 \
    VOICE_DESK_PORT=8030 \
    VOICE_DESK_MODELS=/app/models \
    VOICE_DESK_DB=/app/data/calls.db \
    VOICE_DESK_FETCH_MODELS=1 \
    HF_HUB_DISABLE_TELEMETRY=1
VOLUME ["/app/models", "/app/data"]
EXPOSE 8030

# The first start downloads about 272 MB of models before the server listens, hence the long start period.
HEALTHCHECK --interval=15s --timeout=5s --start-period=600s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r = json.load(urllib.request.urlopen('http://127.0.0.1:8030/healthz', timeout=4)); raise SystemExit(r.get('status') != 'ok')"]

CMD ["voice-desk", "serve"]
