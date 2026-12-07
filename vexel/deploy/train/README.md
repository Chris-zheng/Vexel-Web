# 训练容器（0.8 计划，步骤 B 写好，步骤 D 在 GPU 上用）

所有训练后端（本机、AutoDL、Modal、RunPod）跑的是同一个命令：

```
vexel train run job.json --out <输出目录>
```

输出：`model.onnx`、`card.json`（模型卡：任务、输入要求、训练数据与许可证、SHA-256）、`metrics.json`、`job.json`、`best.pt`。

## 本机

```
uv sync --extra train --extra sem
uv run vexel train example > job.json      # 改 id、数据量、轮数
uv run vexel train check job.json
uv run vexel train plan job.json           # 各后端的时间与费用估计（GPU 后端是演练）
uv run vexel train plan job.json --advise --region cn   # 实测本机速度（只测一次），建议本机还是租 GPU（cn：AutoDL；intl：RunPod、Modal）
uv run vexel train run job.json --out .local/train/out
uv run --extra sem python tests/benchmarks/particle_model_eval.py .local/train/out/<id>/model.onnx
```

## 容器

```
docker build -f deploy/train/Dockerfile -t vexel-train:0.8 .
docker run --rm --gpus all --network=none -v $PWD/job:/job:ro -v $PWD/out:/out vexel-train:0.8
```

只用合成数据的任务不需要联网（`--network=none`）。

## 训练服务器（云端 GPU）

在 GPU 机器（AutoDL / RunPod 实例或任何带 NVIDIA GPU 的服务器）上：

```
uv sync --extra train --extra sem --extra web
export VEXEL_WORKER_TOKEN=$(openssl rand -hex 24)   # 桌面端用同一个
export VEXEL_WORKER_DIR=/root/autodl-tmp/vexel-worker
# 只有该服务器可以接收客户图像时：export VEXEL_WORKER_ALLOW_CUSTOMER=1
uv run vexel train worker --port 8790              # 默认只听 127.0.0.1
```

桌面端：`ssh -N -L 8790:localhost:8790 <gpu 机器>`，再设置 `VEXEL_TRAIN_WORKER_URL=http://localhost:8790` 与 `VEXEL_TRAIN_WORKER_TOKEN`（或写进 `~/.vexel/train/worker.json`）。用服务商的 https 端口时用 `--host 0.0.0.0` 并填 https 地址。之后 `vexel train run job.json --remote`，或 SEM 窗口训练质量里的“云端 GPU”。

## 部署到 AutoDL 与 Modal

步骤见 [docs/deploy_cloud_training.md](../../docs/deploy_cloud_training.md)。海外首选 Modal（`deploy/train/modal_app.py`，`modal deploy` 一次），中国大陆用 AutoDL（从实例保存镜像，弹性部署 API 需企业认证）。

## 步骤 D 还要做的

- AutoDL：从实例保存镜像（AutoDL 不能导入外部镜像）；Modal：`modal deploy deploy/train/modal_app.py`；RunPod 之后按需；
- 在网关上填后端的密钥（只填名字对应的值，见 `vexel train plan job.json --backend autodl` 里的 `secrets`）和真实 GPU 价格（`VEXEL_GPU_PRICE_AUTODL` 等）；
- 把 `vexel.train.backends` 的演练换成真实提交；
- 同一个任务在 AutoDL 和 Modal 上各跑一次，验证集指标差异 < 2%。
