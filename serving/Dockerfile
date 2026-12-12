FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RECGCL_SNAPSHOT=/snapshot

WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-api.txt
COPY __init__.py app.py retrieval.py cold_start.py reranking.py ./serving/

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --start-period=10s --timeout=3s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/openapi.json', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
