# Feast has its own image because it needs pandas < 3, which the fraud model's environment
# does not use.
FROM python:3.12-slim
RUN pip install --no-cache-dir "feast[duckdb,redis]==0.69.0" "confluent-kafka==2.16.2"
RUN useradd --create-home feast && mkdir /state && chown feast /state
USER feast
ENV FEAST_USAGE=False PYTHONUNBUFFERED=1
