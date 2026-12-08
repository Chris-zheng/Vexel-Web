# Deprecated — Consolidated into `vexel/deploy/train/`

The duplicate Node-side GPU worker pack previously located in `deploy/gpu-worker/` has been retired to eliminate split training pipelines and duplicated Modal/container definitions.

## Canonical GPU Training Deployment (Single Source of Truth)

All cloud and remote GPU training jobs now use the unified **`vexel-train-job/1`** contract and deployment assets in:

- **`vexel/deploy/train/Dockerfile`** — Unified training container (`vexel train worker` / `vexel train run`)
- **`vexel/deploy/train/modal_app.py`** — Production Modal L4 container (`cpu=8`, `memory=16384`, per-second billing)
- **`vexel/src/vexel/train/worker.py`** — FastAPI worker (`POST /v1/jobs`, `GET /v1/jobs/{jid}`, `GET /v1/jobs/{jid}/model`)
- **`vexel/src/vexel/train/modal_client.py`** — Direct Modal execution & log streaming
- **`vexel/docs/deploy_cloud_training.md`** — Deployment, billing, and security guide

Configure `VEXEL_TRAIN_WORKER_URL` (or `VEXEL_GPU_TRAIN_ENDPOINT`) in `.env` to connect the Web BFF (`server.ts`) to the same canonical worker.
