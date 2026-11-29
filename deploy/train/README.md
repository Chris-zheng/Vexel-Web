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
uv run vexel train run job.json --out .local/train/out
uv run --extra sem python tests/benchmarks/particle_model_eval.py .local/train/out/<id>/model.onnx
```

## 容器

```
docker build -f deploy/train/Dockerfile -t vexel-train:0.8 .
docker run --rm --gpus all --network=none -v $PWD/job:/job:ro -v $PWD/out:/out vexel-train:0.8
```

只用合成数据的任务不需要联网（`--network=none`）。

## 步骤 D 还要做的

- 把镜像推到 AutoDL 的镜像仓库、Modal、RunPod；
- 在网关上填后端的密钥（只填名字对应的值，见 `vexel train plan job.json --backend autodl` 里的 `secrets`）和真实 GPU 价格（`VEXEL_GPU_PRICE_AUTODL` 等）；
- 把 `vexel.train.backends` 的演练换成真实提交；
- 同一个任务在两个后端各跑一次，验证集指标差异 < 2%。
