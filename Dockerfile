# Use an official Python runtime as a parent image
FROM python:3.11-slim

# libgomp1: OpenMP runtime needed by LightGBM (Elocator v2)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN pip install --no-cache-dir poetry

# Set the working directory in the container to /app
WORKDIR /app

# Copy the pyproject.toml (and poetry.lock if available) into the container
COPY pyproject.toml poetry.lock* /app/

# Configure Poetry
# Disable virtual env creation by Poetry as the container itself is isolated
RUN poetry config virtualenvs.create false

# Install dependencies using Poetry, respecting the lock file
RUN poetry install --no-interaction --no-ansi --only main --no-root
# torch CPU, pinned to the version the v2 models were validated with
RUN pip3 install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

# Stockfish 19 (official release, sha256-pinned; GPLv3, license kept next to the binary). The model runs a shallow
# MultiPV-3 search (depth 10) on every scored position; elocator.v2.sf_features checks the version at startup.
ARG SF_URL=https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
ARG SF_SHA256=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -sSL -o /tmp/sf.tgz "$SF_URL" && echo "$SF_SHA256  /tmp/sf.tgz" | sha256sum -c - \
    && tar xzf /tmp/sf.tgz -C /tmp && install -m 755 /tmp/stockfish/stockfish-linux-x86-64-universal /usr/local/bin/stockfish \
    && mkdir -p /usr/local/share/stockfish && cp /tmp/stockfish/Copying.txt /tmp/stockfish/AUTHORS /usr/local/share/stockfish/ \
    && rm -rf /tmp/sf.tgz /tmp/stockfish && apt-get purge -y curl && apt-get autoremove -y && rm -rf /var/lib/apt/lists/* \
    && printf 'uci\nquit\n' | stockfish | grep -q "id name Stockfish 19"
ENV ELOCATOR_STOCKFISH=/usr/local/bin/stockfish

# Copy your source code into the container
COPY src/ /app/

# Fail the build if any v2 artifact is missing or corrupted (sha256 in MANIFEST.json)
RUN python -c "from elocator.v2.scorer import verify_artifacts; print('v2 artifacts verified:', verify_artifacts())"

# Expose port 8000 to access the FastAPI application
EXPOSE 8000

# Run the FastAPI application using Uvicorn
CMD ["uvicorn", "elocator.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
