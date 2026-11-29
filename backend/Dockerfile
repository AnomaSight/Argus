# Argus API. Build from the repo root: docker compose build (see docker-compose.yml).
FROM python:3.13-slim

# CPU torch by default (~200 MB instead of several GB of CUDA wheels). For a GPU image pass
# --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 and run with GPU access.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN pip install torch torchvision --index-url "$TORCH_INDEX"

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY backend ./backend
# Editable, so argus finds configs/ from the repo root exactly as on a laptop.
RUN pip install -e '.[api]'

# Banks, thresholds and result tables are mounted here read-only (docker-compose.yml).
ENV ARGUS_ARTIFACTS_DIR=/app/artifacts
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=20s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
