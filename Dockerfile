# Use an official Python runtime as a parent image
FROM python:3.12-slim-bookworm

# The installer requires curl (and certificates) to download the release archive
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates

# Download the latest installer
ADD https://astral.sh/uv/install.sh /uv-installer.sh

# Run the installer then remove it
RUN sh /uv-installer.sh && rm /uv-installer.sh

# Ensure the installed binary is on the PATH
ENV PATH="/root/.local/bin/:$PATH"

# Set the working directory
WORKDIR /code

# Copy the pyproject.toml and uv.lock files
COPY pyproject.toml uv.lock README.md /code/
COPY src /code/src

# Install dependencies using uv
RUN uv sync --no-dev

# Download the spaCy English word-vector model
RUN uv run python -m spacy download en_core_web_lg

# Copy the application code
COPY ./app /code/app
COPY ./helper_lib /code/helper_lib
COPY ./models /code/models

# Build the Module 9 QA checkpoint, then perform real policy-gradient
# post-training for Assignment 5. A small number of epochs keeps the Docker
# build practical while still producing an RL-updated GPT-2 checkpoint.
RUN uv run python -m app.train_llm \
        --epochs 1 \
        --batch-size 1 \
        --max-length 64 \
        --output-dir /tmp/gpt2_qa && \
    uv run python -m app.train_llm_rl \
        --model /tmp/gpt2_qa \
        --epochs 3 \
        --batch-size 1 \
        --max-new-tokens 32 \
        --output-dir /code/models/gpt2_format_rl && \
    rm -rf /tmp/gpt2_qa /root/.cache/huggingface

# Command to run the application
CMD ["uv", "run", "fastapi", "run", "app/main.py", "--port", "80"]
