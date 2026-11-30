# Vexel 2.0 Isolated Cloud/Local GPU LoRA Training Sandbox Worker
# - Zero arbitrary user code execution (declarative manifest.json allowlist only)
# - Pre-baked offline vision backbones (runs cleanly with `--network=none`)
# - Non-root UID 10001, read-only rootfs compatible (writes only to /tmp/vexel_work)

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TIMM_CACHE_DIR=/opt/vexel/weights \
    TORCH_HOME=/opt/vexel/weights \
    VEXEL_WEIGHTS_DIR=/opt/vexel/weights \
    VEXEL_WORK_DIR=/tmp/vexel_work

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin vexel \
    && mkdir -p /opt/vexel/app /opt/vexel/weights /tmp/vexel_work \
    && chown -R vexel:vexel /opt/vexel /tmp/vexel_work

WORKDIR /opt/vexel/app

RUN pip install --no-cache-dir \
    "timm>=1.0.9,<2.0.0" \
    "onnx>=1.16.0,<2.0.0" \
    "onnxruntime>=1.19.0,<2.0.0" \
    "pillow>=10.4.0,<12.0.0" \
    "numpy>=1.26.0,<3.0.0"

# Optional build arg to pre-bake offline timm vision weights into the immutable image
ARG PREBAKE_WEIGHTS=0
RUN if [ "$PREBAKE_WEIGHTS" = "1" ]; then \
      HF_HUB_OFFLINE=0 python -c "import timm; timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=True); timm.create_model('resnet34', pretrained=True)"; \
    fi

COPY --chown=vexel:vexel train_worker.py /opt/vexel/app/train_worker.py
COPY --chown=vexel:vexel runpod_handler.py /opt/vexel/app/runpod_handler.py

USER vexel

ENTRYPOINT ["python", "/opt/vexel/app/train_worker.py"]
