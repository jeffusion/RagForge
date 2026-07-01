ARG BUILDKIT_GPU=false

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock* ./

# GPU=true: install default torch (with CUDA); GPU=false: CPU-only torch
ARG BUILDKIT_GPU
RUN if [ "$BUILDKIT_GPU" = "true" ]; then \
      uv pip install --system --no-cache -e ".[reranker]"; \
    else \
      uv pip install --system --no-cache \
        --find-links https://download.pytorch.org/whl/cpu/torch_stable.html \
        -e ".[reranker]"; \
    fi

COPY . .

RUN pip install --no-cache-dir modelscope && \
    python -c "from modelscope import snapshot_download; \
    snapshot_download('BAAI/bge-reranker-v2-m3', cache_dir='/app/model_cache')" && \
    pip uninstall -y modelscope

ENV RERANKER_MODEL_PATH=/app/model_cache/BAAI/bge-reranker-v2-m3
ENV PYTHONUNBUFFERED=1

# Install postgresql-client for migration scripts
RUN apt-get update && apt-get install -y --no-install-recommends postgresql-client && \
    rm -rf /var/lib/apt/lists/*

COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
