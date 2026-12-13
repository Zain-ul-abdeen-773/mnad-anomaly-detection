# MNAD-SA scoring API: CPU image for Hugging Face Spaces, Render, Fly.io or any Docker host.
#
#   docker build -t mnad-api .
#   docker run -p 7860:7860 mnad-api            # then open http://localhost:7860/docs
#
# The production models are downloaded from their GitHub Releases at build time and checked
# against the SHA-256 in models/registry.yaml; a mismatch fails the build.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib PORT=7860 \
    MNAD_MODEL_CACHE=/app/model_cache MNAD_JOBS=/tmp/mnad-jobs

# ffmpeg re-encodes the annotated video to H.264 so browsers can play it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as uid 1000.
RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-serve.txt

COPY src/ src/
COPY scripts/__init__.py scripts/run_on_video.py scripts/
COPY serve/ serve/
COPY models/registry.yaml models/registry.yaml

ARG FETCH_MODELS=1
RUN if [ "$FETCH_MODELS" = "1" ]; then python -m serve.models --fetch; fi \
    && chown -R app:app /app

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"
CMD ["sh", "-c", "uvicorn serve.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
