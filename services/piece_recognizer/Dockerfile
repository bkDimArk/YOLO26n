FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/

# Install system dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    curl ca-certificates gcc git zip \
    libgl1 libglib2.0-0 \
    libpython3-dev g++ && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
ENV PATH="/workspace/.venv/bin:$PATH"
ENV PYTHONPATH="/workspace"

# Install Python dependencies
RUN --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-cache

# Copy application code
COPY ./shared /workspace/shared
COPY ./services/__init__.py /workspace/services/__init__.py
COPY ./services/piece_recognizer /workspace/services/piece_recognizer

# Create nonroot user
RUN groupadd -r nonroot && useradd -r -g nonroot nonroot
RUN chown -R nonroot:nonroot /workspace
USER nonroot

EXPOSE 8003
CMD ["python", "-m", "uvicorn", "services.piece_recognizer.inference:app", "--host", "0.0.0.0", "--port", "8003"]
