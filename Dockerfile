# syntax=docker/dockerfile:1
# Voice Desk with the speech extra (Silero VAD, faster-whisper, Piper) and the speech models serving needs, fetched at
# build time and checked against their SHA-256, so a container starts in seconds with no network: a shared server can
# start it on the first request and stop it when idle. Builds for linux/amd64 and linux/arm64: every compiled
# dependency (CTranslate2, onnxruntime, Piper, PyAV, numpy) has a wheel for both.
#
#   docker compose up --build                                  the console on 127.0.0.1:8030, the call log kept
#   docker run -p 127.0.0.1:8030:8030 -e PUBLIC_MODE=1 IMAGE   public mode, behind a TLS proxy (README, "Hosting it")
FROM python:3.14-slim AS deps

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

# The speech models, in a stage of their own that only models.py feeds, so a change to the code does not download them
# again: Silero VAD, the Piper voice and faster-whisper base.en (about 210 MB). The build fails if one is missing or
# is not the file this project measured.
FROM deps AS models
COPY src/voice_desk/models.py /build/models.py
RUN /app/.venv/bin/python -I /build/models.py /models

FROM deps
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra speech --no-editable

COPY --from=models /models /app/models
RUN useradd --create-home --uid 10001 desk \
    && mkdir -p /app/data \
    && chown desk:desk /app/data
USER desk

ENV PATH="/app/.venv/bin:$PATH" \
    VOICE_DESK_HOST=0.0.0.0 \
    VOICE_DESK_PORT=8030 \
    VOICE_DESK_MODELS=/app/models \
    VOICE_DESK_DB=/app/data/calls.db \
    VOICE_DESK_FETCH_MODELS=0 \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1
# The call log, for the console on localhost. Public mode writes nothing.
VOLUME ["/app/data"]
EXPOSE 8030

# /healthz answers once the speech models are loaded, a few seconds after the start.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r = json.load(urllib.request.urlopen('http://127.0.0.1:8030/healthz', timeout=4)); raise SystemExit(r.get('status') != 'ok')"]

CMD ["voice-desk", "serve"]
