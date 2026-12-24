# syntax=docker/dockerfile:1.7
# FastAPI Backend Runtime Image (Python 3.12 Slim, Non-Root)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend/src \
    PROJECT_ROOT=/app \
    MPLCONFIGDIR=/tmp/matplotlib \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /app

# Install OpenMP shared runtime required by XGBoost / scikit-learn wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Cache-friendly dependency layer parsed directly from pyproject.toml (includes mcp>=2.0)
COPY pyproject.toml README.md constraints.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--retries', '10', '--timeout', '120', '--progress-bar', 'off', '-c', 'constraints.txt', 'setuptools', 'wheel', *deps])"

COPY backend ./backend
COPY config ./config
COPY scripts ./scripts

RUN pip install --no-cache-dir --no-deps --no-build-isolation -e . \
    && groupadd --system --gid 10001 amluser \
    && useradd --system --uid 10001 --gid amluser --create-home amluser \
    && mkdir -p /app/data/raw /app/data/processed /app/data/artifacts /app/data/db /tmp/matplotlib \
    && chown -R amluser:amluser /app /tmp/matplotlib

ENV HOME=/home/amluser

USER amluser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"

CMD ["uvicorn", "api.main:app", "--app-dir", "backend/src", "--host", "0.0.0.0", "--port", "8000"]
