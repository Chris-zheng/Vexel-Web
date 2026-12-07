# 在租用 GPU 上部署 Vexel 训练：AutoDL 与 Modal

2026-12-07。D5 的准备文档。

- 中国大陆用 **AutoDL**：数据不出境。
- 海外用 **Modal**（2026-12-07 决定改为首选）。我们的任务只有几分钟、时间不固定。Modal 按秒计费，空闲时不收费，也不会把任务放到第三方的机器上。
- **RunPod Secure Cloud** 保留为海外长任务的备选：每小时更便宜。

两边运行的是同一个命令（`vexel train run job.json --out <目录>`），安装方式也与 `deploy/train/Dockerfile` 相同。输出都是 `model.onnx`、`card.json`、`metrics.json` 和 `best.pt`，回到桌面端后用 `vexel models import` 导入，检查方式与本机训练的模型相同。

接口说明来自服务商文档（2026-12-07 读取）：AutoDL [弹性部署 API](https://www.autodl.com/docs/esd_api_doc/)、[弹性部署](https://www.autodl.com/docs/elastic_deploy/)、[价格](https://www.autodl.com/docs/price/)；Modal [Functions](https://modal.com/docs/guide/functions)、[Region selection](https://modal.com/docs/guide/region-selection)、[Secrets](https://modal.com/docs/guide/secrets)、[调用已部署的函数](https://modal.com/docs/guide/trigger-deployed-functions)。价格和接口会变，下单前以服务商页面为准。

## 1. Modal（海外）

### 1.1 账号（你来做，一次）

1. 在 modal.com 注册。用公司主体开账号，开发票方便；RunPod 的美国新规见 0.9 计划 1.4 节，Modal 同样是美国公司。
2. 在 Settings → Billing 绑定付款方式。如果有工作区的消费上限，就设一个，第一个月建议 20 美元。每个任务自己也有时长和费用上限（`limits`）。
3. 在 Settings → API Tokens 新建一个令牌，得到 `MODAL_TOKEN_ID` 和 `MODAL_TOKEN_SECRET`：
   - 写进网关服务器的 `/etc/vexel/gateway.env`，或本机测试时的 `.env`；
   - 不要提交到仓库，也不要发到聊天里。

### 1.2 本机登录并试运行

在 `vexel/` 目录下：

```bash
uv run --with modal modal setup        # 浏览器登录，令牌存进 ~/.modal.toml
uv run vexel train example > .local/job.json
uv run --with modal modal run deploy/train/modal_app.py --job .local/job.json
```

- `modal run` 是临时运行：第一次会构建镜像，要几分钟，之后用缓存。
- 跑完会得到 `modal-out.tar.gz`。解开（`tar xzf modal-out.tar.gz`）后导入并检查模型：

```bash
uv run vexel models import out/
```

### 1.3 部署

每次发布新版本时部署一次：

```bash
uv run --with modal modal deploy deploy/train/modal_app.py
```

- **GPU**：默认 L4，可以在部署时设置 `VEXEL_MODAL_GPU=A10G`（或 `L40S`、`A100`）。
- **地区**：默认不限，不加价。如果组织要求数据留在欧洲，设置 `VEXEL_MODAL_REGION=eu`：
  - `eu`、`us` 这类大区加价 1.15 倍；
  - `eu-west` 这类小区加价 1.75 倍。
- **调用**：部署后，网关按名字调用 `modal.Function.from_name("vexel-train", "train")`：
  - `.spawn(job_json)` 立即返回；
  - `.get()` 取回结果（tar.gz）；
  - `.cancel()` 停止任务。
- **计费**：只在函数运行时计费。任务的 `max_minutes` 先停止训练，函数的 4 小时 `timeout` 是最后一道。

### 1.4 在 Vexel 窗口里直接用（直连版，2026-12-07）

给团队和测试者用：用这台电脑自己的 Modal 账号，不经过 Vexel 服务器。

1. 安装 modal（一次）：`uv sync --extra cloud`。
2. SEM 窗口 → 分割 → 标注与训练 → 选“在线 GPU” → 开始训练。
3. 第一次会依次问：
   - **连接 Modal 账号**：打开浏览器，在 Modal 网页上批准这台电脑。令牌存在 `~/.modal.toml`，Vexel 不读取、不上传。
   - **部署**（只在从源码运行时提供）：构建镜像并部署 `vexel-train`，约 5–10 分钟。发布新版本时再部署一次。
4. 训练时进度条显示 Modal 上的训练日志。点“取消”会停止 Modal 上的任务，立即停止计费。
5. 训练完自动下载模型，按与本机训练相同的检查导入，并在留出的区域上与经典方法比较。结果里写明用时和估计费用（按 `backends.GPUS` 的单价）。

- 客户（其他组织）的图像：要先确认该组织同意，才会上传。
- 训练数据和起点模型随任务发送（上限 400 MB），只存在 Modal 的临时容器里，任务结束即删。
- 代码：`src/vexel/train/modal_client.py`；窗口里的检查是 `SemWindow.ensure_cloud`。没有登录 Modal 时，仍使用已设置的训练服务器（`VEXEL_TRAIN_WORKER_URL`）。
- **重新部署**：窗口只在还没有部署时提供“部署”，所以更新已部署的版本要在 `vexel/` 目录里运行 `uv run modal deploy deploy/train/modal_app.py`。镜像有缓存时只要几秒。
- **出错时**：
  - 看日志：`uv run modal app logs vexel-train`；
  - 看镜像构建：`uv run modal image logs <镜像 id>`；
  - 看还在运行（还在计费）的容器：`uv run modal container list`。
- **2026-12-07 第一次真实运行**：训练 10 分钟，加上约 4 分钟启动，约 0.19 美元；内部验证 F1 0.90。详见 `plan_dl_platform.md` 6.4 节。部署时修掉了两个问题：
  - Modal 的 PyPI 镜像让 `--locked` 失败；
  - 容器里找仓库目录出错，容器反复启动失败。

### 1.5 网关接上（D5 的代码部分，待做）

- `vexel.train.backends.submit` 中 `modal` 一项从演练改为上面的 spawn/get：
  - 进度用轮询；
  - 结果存进网关，再交给桌面端。
- 含组织自有图像的任务（bundles）：
  - 只有组织同意才上传；
  - 用 Modal Volume，或继续用网关的文件接口；
  - 任务结束即删。

## 2. AutoDL（中国大陆）

AutoDL 有两种用法。

**弹性部署（API）**

- 能自动开机、关机，适合正式上线。
- 需要**企业认证**的账号，只有通过企业认证才能使用这个功能。
- 镜像只能在网页上从实例保存，**不能从外部导入镜像**。

**普通容器实例（手动）**

- 个人账号也可以用。
- 在网页上开机，用 SSH 隧道连接 `vexel train worker`，用完在网页上关机。
- 适合 D5 的第一轮实测。

### 2.1 账号（你来做，一次）

1. 在 autodl.com 注册，完成实名认证。要用 API，再在 控制台 → 账号安全 完成**企业认证**。
2. 充值。第一个月建议 100 元。
3. 用 API 时，在 控制台 → 设置 → 开发者Token 取得令牌，写进网关的 `/etc/vexel/gateway.env`，名字是 `AUTODL_TOKEN`。

### 2.2 做 Vexel 镜像（一次，之后每个版本更新一次）

1. 在网页上租一台 RTX 4090 实例，按量计费。基础镜像选 PyTorch 2.x、Python 3.12、CUDA 12.x 的官方镜像。
2. 用 SSH 登录，安装 Vexel：

   ```bash
   cd /root
   git clone https://github.com/Chris-zheng/Vexel-Web.git && cd Vexel-Web/vexel
   pip install uv==0.12.13
   uv sync --locked --no-dev --extra train --extra sem --extra web
   ```

   仓库是公开的，里面没有客户数据和权重。GitHub 慢时，用 AutoDL 的学术加速（`source /etc/network_turbo`），或者先在本机打包，再用 `scp` 传上去。
3. 试运行一次，并记下速度。这就是 D5 要实测的 RTX 4090 速度，用来替换 `backends.GPUS` 里的估计值：

   ```bash
   uv run vexel train example > /root/job.json
   uv run vexel train run /root/job.json --out /root/autodl-tmp/out
   ```

4. 在网页上**关机**，选“保存镜像”，命名为 `vexel-train-0.8`。镜像 30 GB 以内免费。
5. 用 API 查出镜像的 `image_uuid`：

   ```bash
   curl -s -X POST https://api.autodl.com/api/v1/dev/image/private/list \
     -H "Authorization: $AUTODL_TOKEN" -H "Content-Type: application/json" \
     -d '{"page_index":1,"page_size":10}'
   ```

### 2.3 手动用法（个人账号，第一轮实测）

1. 用保存的镜像开一台实例。
2. 在实例里启动训练服务：

   ```bash
   cd /root/Vexel-Web/vexel
   export VEXEL_WORKER_TOKEN=<每次新生成的随机串>
   export VEXEL_WORKER_DIR=/root/autodl-tmp/vexel-worker
   uv run vexel train worker --port 8790
   ```

3. 在本机打开 SSH 隧道。命令和端口在实例页面的“SSH 登录”里：

   ```bash
   ssh -N -L 8790:localhost:8790 -p <端口> root@<地址>
   ```

4. 本机设置 `VEXEL_TRAIN_WORKER_URL=http://localhost:8790` 和 `VEXEL_TRAIN_WORKER_TOKEN`，然后运行 `vexel train run job.json --remote`，或者在 SEM 窗口选“云端 GPU”。
5. 用完**马上在网页上关机**：AutoDL 开机就计费，按秒计算。

### 2.4 弹性部署（企业认证后，网关自动做）

网关每个任务做四步：

1. **创建**：`POST /api/v1/dev/deployment`，`deployment_type: "Container"`。
   - `container_template`：
     - `image_uuid`：上面保存的镜像；
     - `gpu_name_set: ["RTX 4090"]`，`gpu_num: 1`；
     - `dc_list`：可用的数据中心；
     - `price_from` / `price_to`：价格上限，单位是 元×1000；
     - `cmd`：在 6006 端口启动训练服务：

       ```bash
       cd /root/Vexel-Web/vexel && VEXEL_WORKER_TOKEN=<一次性随机串> VEXEL_WORKER_DIR=/root/autodl-tmp/w \
         uv run vexel train worker --host 0.0.0.0 --port 6006
       ```

       一次性随机串由网关为这个任务生成，任务结束即作废。
2. **等待就绪**：`POST /api/v1/dev/deployment/container/list`，等到容器状态是 `running`，取出 `info.service_6006_port_url`（https 地址）。
3. **交给 worker**：用这个地址调用 worker 的 `/v1/jobs`，与本机的 `--remote` 是同一套接口。完成后从 `/v1/jobs/{id}/model` 下载模型。
4. **删除部署**：`DELETE /api/v1/dev/deployment`，计费随即停止。

注意：

- 部署的容器**关机后数据立即释放**。所以结果必须在删除部署之前下载完。`cmd_before_shutdown` 只有 5 秒，不能依赖它上传。
- 数据盘固定 50 GB，不能扩容。20 万张 256 px 的合成图大约需要 105 GB，放不下，要减少图像数量或尺寸（见 6.2 节）。
- 网关必须对每个任务设时长上限，到点无论如何都删除部署，防止忘记关机。
- `price_from` 的单位：文档的 JSON 示例写 100（0.1 元），Python 示例写 10。第一次调用时要核对。

## 3. 第一轮实测（D5 的验证门）

1. 同一个任务（`vexel train example`，加大到 3000 张 × 60 轮）分别在本机、AutoDL 4090、Modal L4 上各跑一次。记录以下几项，写进 `docs/plan_dl_platform.md` 的 D5 结果：
   - 开机时间；
   - 每秒处理的图像数；
   - 总用时和费用；
   - 验证集 F1。
2. 判断标准：
   - 两个云端的验证指标相差 < 2%；
   - 估计时间与实测相差在 30% 以内。
3. 用实测速度替换 `backends.GPUS` 里的 `speed`，用账单上的价格替换 `usd_per_hour`。
