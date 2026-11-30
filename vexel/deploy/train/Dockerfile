# Vexel training container: the same image on every GPU backend (AutoDL, Modal, RunPod).
#   docker build -f deploy/train/Dockerfile -t vexel-train:0.8 .
#   docker run --rm --gpus all --network=none -v $PWD/job:/job:ro -v $PWD/out:/out vexel-train:0.8
# Synthetic-data jobs need no network; a job with data bundles needs it to fetch them.
# PyTorch's Linux wheels bring their own CUDA runtime: the host needs only the NVIDIA driver.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir uv==0.12.13 \
    && useradd --uid 10001 --create-home vexel
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra train --extra sem && chown -R vexel /app
USER vexel
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
ENTRYPOINT ["vexel", "train", "run", "/job/job.json", "--out", "/out"]
