FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests
COPY pyproject.toml requirements.txt README.md ./

RUN mkdir -p /app/data

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).read()"

CMD ["python3", "-m", "guqin_silk_rank", "serve", "--host", "0.0.0.0", "--port", "8080", "--db", "/app/data/luthier_ledger.sqlite3"]
