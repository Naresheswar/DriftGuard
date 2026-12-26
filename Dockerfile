FROM python:3.12-slim
# XGBoost needs OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# Dependencies first, so that a code change does not reinstall them. The constraints file holds
# the exact versions every reported result was made with.
COPY pyproject.toml constraints.txt ./
RUN mkdir -p src/driftguard && pip install --no-cache-dir -c constraints.txt -e ".[dev]"
COPY . .
RUN useradd --create-home app && mkdir demo-state && chown -R app /app
USER app
# Passive waiting stops XGBoost threads from fighting over a busy processor.
ENV OMP_WAIT_POLICY=PASSIVE GIT_PYTHON_REFRESH=quiet MLFLOW_DISABLE_AGENT_HINT=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["driftguard"]
