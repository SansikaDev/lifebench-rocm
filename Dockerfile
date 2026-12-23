# ROCm PyTorch base — pin to a known Instinct-compatible tag.
# Override with: docker build --build-arg ROCM_IMAGE=...
ARG ROCM_IMAGE=rocm/pytorch:rocm6.2_ubuntu22.04_py3.10_pytorch_release_2.3.0
FROM ${ROCM_IMAGE}

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md Makefile ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs

RUN pip install --no-cache-dir -e ".[dev]"

ENV PYTHONUNBUFFERED=1
ENV LIFEBENCH_RESULTS_DIR=/workspace/results

CMD ["make", "validate"]
