# Multi-service Production Dockerfile for Customer Churn Engine (PostgreSQL)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONFIG_PATH="config.yaml" \
    MLFLOW_ALLOW_FILE_STORE="true" \
    MLFLOW_DISABLE_AGENT_HINT="1"

WORKDIR /app

# Install system dependencies & PostgreSQL client libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and configurations
COPY config.yaml .
COPY .env.example .env
COPY sql/ sql/
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY tests/ tests/

# Create runtime directories
RUN mkdir -p data/raw data/processed models reports mlruns

# Generate sample datasets and pre-fit pipelines
RUN python src/generate_sample_data.py && \
    python src/ingest.py && \
    python src/features.py && \
    python src/train.py && \
    python src/evaluate.py && \
    python src/explain.py

EXPOSE 8000 8501

# Default launch command runs FastAPI service
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
