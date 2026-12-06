# Reproducible build: base image pinned by digest, every Python dependency
# pinned by version AND sha256 hash (pip --require-hashes refuses anything else).
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src:/app/tests \
    HYPOTHESIS_PROFILE=ci \
    OMP_NUM_THREADS=1

WORKDIR /app
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock && pip check

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8080
# Default: tests -> sample pricing run -> fresh out-of-sample market -> benchmark.
# Evaluate on your own data:  docker run --rm -v /abs/data:/data -e INPUT=/data yubi-bond-engine
CMD ["bash", "scripts/run_all.sh"]
