FROM python:3.9-slim

WORKDIR /app

# Build deps needed by some transitive packages (e.g. tokenizers, cryptography)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies before copying source code so this layer is
# cached unless pyproject.toml changes
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

# Config is copied separately so runtime volume mounts override it cleanly
COPY config/ ./config/

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
