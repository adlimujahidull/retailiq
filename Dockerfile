# Multi-stage Dockerfile for RetailIQ Platform
FROM python:3.11-slim as base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition and source files
COPY pyproject.toml README.md /app/
COPY src/ /app/src/
COPY dashboard/ /app/dashboard/

# Install retailiq package and dependencies
RUN pip install --no-cache-dir -e .

EXPOSE 8000 8501

CMD ["uvicorn", "retailiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
