FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib-gridlock \
    DATA_DIR=/app/data \
    PORT=8001

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-serve.txt \
    && pip install --no-cache-dir psycopg2-binary

COPY app ./app
COPY registry ./registry
COPY jobs ./jobs
COPY training ./training
COPY artifacts ./artifacts

RUN mkdir -p /app/data/weekly ./artifacts/local_current ./artifacts/registry/versions

EXPOSE 8001

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
