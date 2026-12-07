# 0.9 评估与计划：在线 GPU 训练、荧光细胞模块

日期：2026-12-04。状态：**草案，待确认**（第 4 节列出需要你决定的事）。确认后再开发。

可信度标注：**高**＝多个独立来源或本机实测一致；**中**＝一个可靠来源；**低**＝估计、来源单一或互相矛盾。

---

## 0. 结论先说

1. **在线 GPU 训练值得做，但理由与原先设想不同。** 对现在的小 U-Net（`unet_s`，2 M 参数），一台 Apple 芯片的 Mac 本机就够快（实测见 1.1）。在线 GPU 的真正价值在于三类情况：
   - 客户只有**没有独立显卡的 Windows 电脑**：同一训练在 4 核 CPU 上要约 8 小时，租 GPU 只要几分钟；
   - 训练或微调**大模型**：Cellpose-SAM、CellSAM、SubCellSeg 这类模型在 CPU 上不可行；
   - 用大量合成图训练**基础模型**。

   服务器按客户所在地分开：**中国大陆用 AutoDL，海外用 RunPod（Secure Cloud）**；Modal 作为海外的备选（按秒计费、接口最简单）。
2. **荧光模块可以做，但你点名的两个默认模型里，CellSAM 不能作为商用默认。** CellSAM 的代码是 Apache-2.0，但**权重要用 DeepCell 账号的令牌下载，条款为非商业学术使用**。SubCellSeg（BSD-3）可以做默认，但它是**三维、语义（不分个体）、需要 NVIDIA GPU** 的模型，正好依赖第 1 条的在线 GPU。另外，Cellpose 官方说明它的**所有模型都用 CC-BY-NC 数据训练**，商用同样不清楚。商用无障碍的组合是：StarDist（细胞核）、InstanSeg（细胞，多通道）、micro-SAM（交互）、SubCellSeg（亚细胞三维）。CellSAM、Cellpose-SAM 适合做“科研用途”插件。见 2.2。
3. **建议顺序**：先做在线 GPU 的真实部署（2–3 周），因为 SubCellSeg 和大模型都依赖它；再做荧光模块（约 10–12 周，可与前者部分并行）。

---

## 1. 在线 GPU 训练

### 1.1 训练效率：本机实测

这次在开发机（Apple M5 Pro）上实测：`unet_s` 与 `unet_m`，256×256，batch 16，只测前向、反向与参数更新，不含数据生成。

| 设备 | `unet_s`（2.0 M 参数） | `unet_m`（7.9 M） | “云端”质量任务（3000 张 × 60 轮）只算计算 |
| :-- | --: | --: | :-- |
| Apple M5 Pro（MPS） | 155 张/秒 | 58 张/秒 | `unet_s` 约 19 分钟，`unet_m` 约 51 分钟 |
| CPU，4 线程（相当于普通办公电脑） | 6 张/秒 | — | `unet_s` 约 **7.7 小时** |
| RTX 4090 / L4（租用） | **未实测**，估计为 M5 Pro 的 4–10 倍 | | 估计 3–10 分钟（**低**可信度，第一次真实部署时测） |

几点观察：

- 以前的真实训练（`sem-particles-local-2`，2400 张 × 20 轮，9.1 分钟）折算约 **88 张/秒**，只有纯计算速度的一半多。说明**合成训练图的生成（CPU）占了很大一部分时间**。在 GPU 服务器上，这部分要用多进程并行，否则 GPU 会闲着。可信度：高（本机数据）。
- 每次租用还有固定开销：启动实例、拉取镜像、上传数据，估计 2–5 分钟（低）。对几分钟的小任务来说，这部分占大头。所以要用**预先做好的镜像**，并按任务结束立即释放。

### 1.2 训练效果

- 0.8 的记录显示，同一流水线下**更多合成图、更多轮次确实更好**：第一版颗粒模型（1200 张、12 轮）F1 0.923，暗颗粒计数偏多 27–49%；加入极性反转并增加到 2400 张、20 轮后问题解决（`progress_0.8_stepB.md`）。可信度：高（本机数据）。
- 但“云端质量”（3000 张 × 60 轮）比本机“标准”到底好多少，**还没有测过**。计划里把它作为验证门：同一评测集上，云端模型必须比本机快速微调**显著更好**，否则云端只用于没有显卡的电脑和大模型。
- 大模型的微调时间（外部数据）：一篇学位论文报告，Cellpose-SAM 用 QLoRA 微调在单张 A100 上约 15 分钟（[Chalmers](https://odr.chalmers.se/bitstreams/14ff6d44-c5be-49b4-87ce-939dda07906f/download)，中）；SubCellSeg 在 GPU 上推理一个 z-stack 约 10–15 秒，2 核 CPU 上约 957 秒（[SubCellSeg README](https://github.com/AllenCell/SubCellSeg)，中）。**这类模型离不开 GPU。**

### 1.3 服务器比较

价格随时间和地区变化很大，以下只用于比较，下单前以官网为准。

| | **AutoDL** | **RunPod** | **Modal** | Vast.ai | Lambda |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 适合谁 | **中国大陆客户** | **海外客户** | 海外，偶发小任务 | 只用合成数据时 | 大规模训练 |
| RTX 4090 每小时 | 约 1.88–1.98 元（[官网](https://www.autodl.com/)；[掘金 12 月横评](https://juejin.cn/post/7714149956782129178)），中 | Community 约 0.34 美元，Secure 约 0.69 美元（[对比](https://aicostcalculators.com/gpu-cloud-pricing-comparison/)），中 | 没有 4090；L4 约 0.80 美元，T4 约 0.59 美元（[官网](https://modal.com/pricing)），高 | 约 0.22–0.54 美元（市场竞价），中 | 没有 4090 |
| 计费 | 按秒 / 包日 / 包月 | 按秒 | 按秒，只算运行时间 | 按秒 | 按小时 |
| 编程接口 | 弹性部署 API，开发者令牌（[文档](https://private.autodl.com/docs/esd_api_doc/)），中 | REST API v2（**v1 于 2026-12-01 停用**，v2 仍是 beta）（[文档](https://docs.runpod.io/api-reference-v2/overview)），高 | Python SDK，最省事 | 有 | 有 |
| 数据 | 数据留在国内 | Secure Cloud 是数据中心；Community 是第三方主机 | 美国为主 | 主机未经验证，**不放客户数据** | — |

推荐：

- **中国大陆：AutoDL**，RTX 4090（24 GB）就够了。一次 `unet_s` 云端任务估计不到 1 元。
- **海外：RunPod Secure Cloud**，RTX 4090 或 L4；接口用 v2。**Modal** 作为备选：不用管实例，适合偶发的小任务，但每小时更贵，也没有 4090。
- **不需要 A100 或 H100**：Vexel 的模型都不大；只有全量微调 Cellpose-SAM 这类 ViT-L 模型时才可能需要 40 GB 以上显存，到时再测。
- **Vast.ai 不放客户数据**（主机未经验证）。**Lambda** 面向大规模训练，对我们不划算。

### 1.4 合规

- **客户数据**：沿用现在的规则，只有组织选择加入才上传，任务结束即删除（`train/worker.py` 已实现）。
- **中国大陆客户的数据不出境**：只走 AutoDL。《促进和规范数据跨境流动规定》（2024-03）放宽了出境条件，但图像如含可识别人员，属于敏感个人信息，门槛更低（[网信办](https://www.cac.gov.cn/2026-03/23/c_1775999628849905.htm)，中）。我们的显微图像一般不涉及个人信息，但**不出境**最省事。
- **美国远程访问新规（2026-11-19 生效）**：BIS 的临时最终规则《Addressing Remote Access to Advanced Semiconductors》，要求为总部在中国大陆、香港、澳门的公司提供大规模算力的数据中心申请许可（门槛为合计 1200 万 TPP，约 760 张 H100）（[汉坤律师事务所](https://www.hankunlaw.com/portal/article/index/cid/8/id/17435.html)；[Latham & Watkins](https://www.lw.com/en/insights/us-commerce-department-adopts-rule-restricting-remote-access-to-advanced-ai-chips)，高）。
  - 租一两张 4090 远低于门槛；
  - 但服务商会加强客户身份审查，**总部在中国的公司直接租用海外 GPU 可能被拒或受限**（中）。
  - 所以：**大陆客户和 Vexel 自己（若主体在中国）走 AutoDL**，海外服务器只给海外客户用。如果 Vexel 有海外主体，由它开 RunPod 账号。

### 1.5 要做的事

已有：`train/worker.py`（GPU 机器上的训练服务）、`train/remote.py`（桌面端客户端），只在本机测过。

1. **镜像**：一个 Docker 镜像，包含 worker、PyTorch、预下载的基础权重；数据生成改成多进程。
2. **服务商接口**：AutoDL 弹性部署、RunPod v2、Modal，各写一个“创建 → 等待就绪 → 交给 worker → 释放”的适配层，统一成一种接口。
3. **按地区选服务商**：组织设置里写明地区，大陆只用 AutoDL。
4. **费用与安全**：每个任务有时长和费用上限；空闲自动释放；令牌只放在 `.env` 或系统钥匙串；界面上显示预计费用和实际费用。
5. **验收**：同一任务在 AutoDL 和 RunPod 各跑一次（指标相差 < 2%）；记录速度、启动时间、费用；云端质量与本机快速微调的对比。

---

## 2. 第三个模块：荧光细胞

### 2.1 范围

荧光显微图像（宽场、共聚焦，二维为主，可选 z-stack 与时间序列），**多通道**：

- 分割细胞核、细胞、亚细胞结构；
- 按细胞、按通道测量强度；
- 阳性判读、斑点计数、共定位。

与已有的 `plan_cell_segmentation.md`（电镜细胞）是两件事：那份讲的是灰度电镜图；这里是新模块，有自己的读取、通道面板、预处理和测量。层级测量（细胞 → 子结构）两边共用。

### 2.2 模型评估

许可证来自 GitHub 仓库（2026-12-04 用 GitHub API 查询）；“权重”一行另行核实。

| 模型 | 任务 | 代码许可 | 权重 / 训练数据 | 商用 | 硬件 | 评价 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **CellSAM**（Van Valen，Nature Methods 2025-12） | 二维细胞实例分割，多模态通用 | Apache-2.0 | 权重要用 `users.deepcell.org` 的令牌（`DEEPCELL_ACCESS_TOKEN`）下载（[代码](https://github.com/vanvalenlab/cellSAM)，高）；DeepCell 的模型与数据为“修改版 Apache，仅限非商业学术使用”（[DeepCell 文档](https://vanvalenlab.github.io/deepcell-types/site/API-key.html)，中） | **否**（需与 Caltech 谈许可） | GPU 为佳 | 精度好；有人报告领不到令牌（[issue](https://www.github.com/vanvalenlab/deepcell-tf/issues/694)） |
| **SubCellSeg**（Allen，2026-11 预印本） | **三维**亚细胞结构，**语义**掩膜 | BSD-3 | Allen 自有数据训练，约 65 MB，首次使用时自动下载 | 是（建议仍向作者确认权重许可） | **NVIDIA GPU**；CPU 一个 z-stack 约 16 分钟 | 13 种结构平均 Dice 0.909（作者数据）；弥散信号（如 EZH2）效果差；计数要再做分水岭；0.1 版，4 星（[README](https://github.com/AllenCell/SubCellSeg)，中） |
| **Cellpose-SAM**（`cpsam_v2`，2026-06） | 二维与三维的细胞与细胞核 | BSD-3 | 官方说明：**所有 Cellpose 模型都用 CC-BY-NC 数据训练**（[README](https://github.com/MouseLand/cellpose)，高） | **不清楚**（需向作者确认） | GPU 为佳；有 MPS | 独立评测：18 个数据集上优于 CellSAM 和 StarDist（[Chalmers](https://odr.chalmers.se/bitstreams/14ff6d44-c5be-49b4-87ce-939dda07906f/download)，中）；成熟，用户最多 |
| Cellpose 3（`cyto3`、`nuclei`） | 二维细胞、细胞核，自带图像复原 | BSD-3 | 同上 CC-BY-NC | 不清楚 | CPU 可用 | 比 Cellpose-SAM 轻 |
| **StarDist**（`2D_versatile_fluo`） | 细胞核（凸形） | BSD-3 | DSB 2018 子集（[README](https://github.com/stardist/stardist)）；数据许可**待核实** | 多半可以 | **CPU 快** | 细胞核的标准做法，成熟 |
| **InstanSeg** | 细胞核与细胞，**与通道数无关**的多通道 | Apache-2.0 | 各模型单独标许可（[论文](https://arxiv.org/abs/2408.15954)） | 多半可以（逐个核实） | CPU 快 | 适合多重荧光（multiplex）；比 Cellpose 新，用户较少 |
| Mesmer（DeepCell） | 组织多重荧光，细胞核与细胞膜 | Apache-2.0 | 同 CellSAM，非商业 | 否 | | 与 CellSAM 同样的问题 |
| **micro-SAM** | 交互与自动分割（光镜、电镜专门权重） | MIT | BioImage.IO 上逐个核实 | 多半可以 | CPU/GPU | 与 Vexel 已有的“点选轮廓”衔接最好 |
| Omnipose | 细菌、细长细胞 | 未声明（NOASSERTION） | | 不清楚 | | 对象主要是细菌，暂不考虑 |

**建议**：按许可分两层，界面上标明。

- **默认（商用无障碍）**：
  - 细胞核：StarDist；
  - 细胞：InstanSeg，或“细胞核 + 膜或胞质通道”的种子分水岭；
  - 亚细胞三维：SubCellSeg（需要 GPU：本机 NVIDIA 或在线 GPU）；
  - 交互修正：micro-SAM，或已有的点选轮廓。
- **科研用途插件（用户自己同意条款、自备权重或令牌）**：CellSAM、Cellpose-SAM、Mesmer。组织模式下管理员可以禁用。

**已决定（2026-12-04）：默认用 CellSAM（非商业）。** 具体做法：

- 权重不随 Vexel 分发（条款不允许）：第一次使用时，界面说明“CellSAM 仅限非商业学术使用”，用户确认后填入自己的 DeepCell 访问令牌（存在系统钥匙串），Vexel 下载权重到用户目录；确认记录写入设置与每次运行的记录。
- 没有令牌、没有确认，或组织管理员禁用了非商业模型时，自动退回 StarDist（细胞核）+ InstanSeg（细胞），并在结果里写明用的是哪个模型。
- SubCellSeg 仍是亚细胞三维的默认；Cellpose-SAM 作为另一个科研插件。
- 同时向 Caltech 询问商业许可（为企业客户准备）。

### 2.3 多通道荧光：常用分析功能与图像处理

**读取与显示**

- 格式：OME-TIFF、CZI（Zeiss）、ND2（Nikon）、LIF（Leica），用 `bioio` 系列读取；保留元数据（通道名、激发与发射波长、像素尺寸、z 步长）。
- 每个通道一个颜色，叠加显示；各通道单独调范围；16 位数据不截断。
- 最大投影或最佳焦面选择。

**预处理**（顺序固定：校正 → 去串扰 → 分割与测量，延续 0.8 的“分割一律在预处理后的图上”）

| 步骤 | 方法 | 说明 |
| :-- | :-- | :-- |
| 暗电流与偏置 | 减去暗场或相机偏置 | 强度测量的前提 |
| 平场校正 | BaSiC（从一组图里估计平场与暗场）（[Nature Commun. 2017](https://www.doi.org/10.1038/NCOMMS14836)，高），或用户提供的平场图 | 拼图、批量测强度时必须做 |
| 背景扣除 | 滚球、顶帽；按细胞的局部环形背景 | 共定位与 Manders 对背景很敏感 |
| 串扰校正（bleed-through） | 用单染对照测出串扰系数后扣除；通道数不少于荧光团数时用线性解混（[Zeiss](https://zeiss-campus.fsu.edu/articles/spectralimaging/introduction.html)，高） | 新增“对照样品”流程 |
| 通道配准 | 用多色微珠估计通道间的平移（色差） | 共定位前必须做 |
| 去噪、反卷积 | 已有；荧光用理论 PSF（数值孔径、波长），不用电镜的高斯束斑 | 复用 0.8 的算子 |
| 光漂白校正 | 时间序列按指数衰减拟合校正 | 只用于时间序列 |
| 质控 | 逐通道检查饱和像素比例、信噪比、焦点 | 饱和的细胞不参与强度统计 |

**分割**

- 细胞核：DAPI 或 Hoechst 通道 → StarDist 等模型；
- 细胞：膜或胞质通道 → 模型；没有膜通道时，从细胞核向外扩张或做种子分水岭；
- 胞质 = 细胞 − 细胞核；核周环；
- 亚细胞结构：SubCellSeg（三维）或斑点与区域检测，**归属到所在细胞**（与电镜计划共用层级测量）。

**测量（每个细胞 × 每个通道）**

- 形态：面积、周长、圆度、长短轴。
- 强度：均值、积分强度、校正后的总荧光（CTCF）。
- 核质比：如 NF-κB、YAP、TFEB 的入核。
- 阳性判读：逐通道阈值（手动、Otsu 或阴性对照），单阳、双阳的四象限与比例。复用液滴模块的阴阳判读与统计。
- 斑点计数：LoG 或 DoG 检测，每个细胞的斑点数与强度（FISH、γH2AX 焦点、囊泡）。
- 共定位，按细胞计算：
  - 加阈值的 Pearson；
  - Manders M1、M2，用 Costes 自动阈值，并用随机打乱检验显著性；
  - 基于对象的重叠率与最近距离。

  来源：Bolte 与 Cordelières 的综述（[PubMed 17210054](https://pubmed.ncbi.nlm.nih.gov/17210054/)）；对象法与强度法结合（[PMC5244660](https://pmc.ncbi.nlm.nih.gov/articles/PMC5244660)），高。
- 比值成像：FRET 比、钙离子比值（逐像素比值，分母加阈值）。
- 时间序列（第二步）：细胞追踪、每个细胞的强度曲线。

**输出**：每个细胞一行的表、每张图的汇总；批量与分组统计、报告复用已有平台。

### 2.4 技术要点

- 这些模型是 PyTorch 模型，不是 Vexel 现在导入的 ONNX。做法：放进可选的安装组件 `[fluo]`，在**单独的进程**里运行（许可隔离，崩溃也不影响主窗口），与 SAM 一样按需下载权重到用户目录。
- 没有 GPU 的电脑：二维小模型（StarDist、InstanSeg）在 CPU 上可用。SubCellSeg 和大模型可以走在线 GPU 推理，但这要**把图像发到服务器**，与现在“图像默认不离开本机”的原则冲突，需要组织明确选择加入（需要你决定的第 4 条）。

---

## 3. 阶段与验证门

| 阶段 | 内容 | 工期（粗估） | 验证门 |
| :-- | :-- | :-- | :-- |
| **G1 在线 GPU 真实部署** | 镜像、多进程数据生成；AutoDL 与 RunPod 适配；按地区选择；费用上限与自动释放 | 2 周 | 同一任务两个服务商指标差 < 2%；记录速度、启动时间、单次费用；云端质量 vs 本机快速微调的对比报告 |
| G2 界面与 Modal（可选） | 训练面板显示预计与实际费用、进度；Modal 后端 | 1 周 | 一个 Windows 无显卡电脑从界面完成一次云端训练 |
| **F0 数据与评测集** | 公开荧光数据（逐个列许可：BBBC、Cell Tracking Challenge、Allen Cell、DSB 2018 等）；二维细胞核、细胞、多通道，各 ≥ 30 张有真值；指标：AP50、计数误差、强度测量误差 | 1.5 周 | 数据清单与许可经你确认 |
| F1 模块骨架 | 注册第三个模块；多格式读取、通道面板与叠加显示；工作流框架沿用 SEM 窗口（专家模式、按图像自动调整、任务条） | 2 周 | 四种格式各打开一张真实图，元数据正确 |
| F2 预处理 | 平场（BaSiC）、背景扣除、串扰校正与解混、通道配准、质控 | 2 周 | 合成图上已知串扰与平场能被还原（误差 < 2%） |
| F3 分割模型 | 单独进程的模型运行器；StarDist、InstanSeg、micro-SAM、SubCellSeg（GPU）；科研插件：CellSAM、Cellpose-SAM；全部在 F0 评测集上与经典方法对比 | 2.5 周 | 默认细胞核模型 AP50 ≥ 0.85；默认细胞模型优于经典方法；许可标记与禁用正确 |
| F4 测量 | 每细胞每通道强度、核质比、阳性判读、斑点、共定位（Pearson、Manders 与 Costes、对象法） | 2 周 | 合成图上共定位系数与已知值误差 < 0.05；与 Fiji（Coloc 2）在同一图上结果一致 |
| F5 三维与在线推理 | SubCellSeg 的 z-stack 流程；在线 GPU 推理（需组织同意） | 1.5 周 | 一个 z-stack 在线推理 < 1 分钟（含上传） |
| F6 报告、批量、文档 | 每细胞表、批量与分组统计、用户手册、内测说明 | 1 周 | 全部测试通过；中英文界面 |

合计：在线 GPU 约 3 周；荧光模块约 14.5 周。G1 与 F0、F1 可以并行。

---

## 4. 需要你决定

**2026-12-04 的决定**：默认 CellSAM（非商业）；首批用户以**二维宽场 / 共聚焦**多通道图为主（三维与时间序列后置）；**先做荧光模块**，在线 GPU 随后；开 **AutoDL 与 RunPod** 两个账号（RunPod 只给海外客户）；组织**选择加入后**允许把图像发到在线 GPU 推理（默认关，任务后删除）。


1. ~~默认模型的许可路线~~ **已决定：默认 CellSAM（非商业），见 2.2。** 原选项：
   - (a) 默认只用商用无障碍的模型，CellSAM 与 Cellpose-SAM 做科研插件（我的建议）；
   - (b) 默认用 CellSAM 或 Cellpose-SAM，第一次使用时确认非商业；
   - (c) 先联系 Caltech 与 Cellpose 作者询问商业许可（可与 a 同时做）。
2. **荧光用户是谁、什么图**：高校还是企业；二维宽场、共聚焦 z-stack，还是活细胞时间序列？这决定 SubCellSeg（三维）和时间序列的优先级。
3. **账号与预算**：开 AutoDL 与 RunPod 账号（Modal 可选），给一个每月测试预算。Vexel 的公司主体在哪里（关系到 1.4 的美国新规）？
4. **在线推理**：是否允许（组织选择加入后）把图像发到在线 GPU 做推理？目前的原则是图像默认不离开本机。
5. **顺序**：先在线 GPU（G1），还是先荧光模块？我建议先做 G1，同时开始 F0、F1。

## 参考

- 在线 GPU：[AutoDL](https://www.autodl.com/)、[AutoDL 弹性部署 API](https://private.autodl.com/docs/esd_api_doc/)、[RunPod API v2](https://docs.runpod.io/api-reference-v2/overview)、[Modal 价格](https://modal.com/pricing)、[GPU 价格对比（2026-04）](https://aicostcalculators.com/gpu-cloud-pricing-comparison/)、[国内 GPU 平台横评（2026-12）](https://juejin.cn/post/7714149956782129178)
- 合规：[BIS 远程访问规则（汉坤，2026-11-18）](https://www.hankunlaw.com/portal/article/index/cid/8/id/17435.html)、[Latham & Watkins](https://www.lw.com/en/insights/us-commerce-department-adopts-rule-restricting-remote-access-to-advanced-ai-chips)、[网信办](https://www.cac.gov.cn/2026-03/23/c_1775999628849905.htm)
- 模型：[CellSAM](https://github.com/vanvalenlab/cellSAM)、[DeepCell 访问令牌](https://vanvalenlab.github.io/cellSAM/API-key.html)、[SubCellSeg](https://github.com/AllenCell/SubCellSeg)、[SubCellSeg 预印本](https://www.biorxiv.org/content/10.64898/2026.11.10.765799v1)、[Cellpose](https://github.com/MouseLand/cellpose)、[StarDist](https://github.com/stardist/stardist)、[InstanSeg](https://arxiv.org/abs/2408.15954)、[micro-SAM](https://github.com/computational-cell-analytics/micro-sam)、[独立评测（Chalmers）](https://odr.chalmers.se/bitstreams/14ff6d44-c5be-49b4-87ce-939dda07906f/download)
- 方法：[共定位综述（Bolte & Cordelières 2006）](https://pubmed.ncbi.nlm.nih.gov/17210054/)、[对象与强度结合的共定位](https://pmc.ncbi.nlm.nih.gov/articles/PMC5244660)、[BaSiC](https://www.doi.org/10.1038/NCOMMS14836)、[光谱解混（Zeiss）](https://zeiss-campus.fsu.edu/articles/spectralimaging/introduction.html)

## 未确认的事

- RTX 4090 / L4 上的实际训练速度和启动开销（G1 第一次部署时测）。
- StarDist 训练数据（DSB 2018）、InstanSeg 与 micro-SAM 各个权重的许可。
- CellSAM 权重条款的原文（`users.deepcell.org`，需登录才能看到）。
- SubCellSeg 能否在 Apple MPS 上运行（官方只列 Windows 与 Linux）。
