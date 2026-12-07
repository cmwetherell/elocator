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

# Stockfish is no longer installed: the API stopped calling it (game analysis is model-only).

# Copy your source code into the container
COPY src/ /app/

# Fail the build if any v2 artifact is missing or corrupted (sha256 in MANIFEST.json)
RUN python -c "from elocator.v2.scorer import verify_artifacts; print('v2 artifacts verified:', verify_artifacts())"

# Expose port 8000 to access the FastAPI application
EXPOSE 8000

# Run the FastAPI application using Uvicorn
CMD ["uvicorn", "elocator.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
