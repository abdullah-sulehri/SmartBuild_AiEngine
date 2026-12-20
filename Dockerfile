# ==============================================================================
# SmartBuild_AiEngine (Python 3.12 FastAPI + XGBoost + RF + Prophet) — Dockerfile
# ==============================================================================
FROM python:3.12-slim

WORKDIR /app

# libgomp1 is required by XGBoost (OpenMP runtime); curl is used by HEALTHCHECK
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Run as non-root user while keeping /app/models & /app/artifacts writable
# for live_market_benchmarks.json syncs
RUN useradd --system --uid 1001 --create-home aiuser && \
    chown -R aiuser:aiuser /app

USER aiuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

# Single worker ensures in-memory _live_market_benchmarks & _retrain_lock stay consistent
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
