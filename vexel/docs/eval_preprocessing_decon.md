# 评估：预处理算法在三个模块中的通用性，以及去卷积算法选型

日期：2026-12-23 · 代码基于 `5c6b09a`（主分支）· 只是评估，本文不改代码

## 0. 结论速览

1. **预处理没有在三个模块里通用。** 共享层 `vexel/ops/preprocess.py` 只有 4 个基础算子：时间中值背景、高斯、中值、顶帽/高斯背景。真正的降噪、去卷积、背景校平在 SEM 包里（`packs/sem/process.py`），平场、偏置、串扰解混、通道配准在荧光包里（`packs/fluo/prep.py`），两边各写了一份。液滴界面只用时间中值背景，而且是配方里写死的。
2. **重复实现**：噪声估计（MAD）在 4 个地方各写一份；滚球背景 2 份（都先缩小图再算）；高斯大尺度背景 3 份；中值、高斯去噪 2 份；顶帽 2 份。
3. **缺失**：
   - 荧光没有去卷积（0.9 计划第 146 行写了“复用 0.8 的算子”，没做）；
   - 荧光没有降噪；
   - 荧光平场只有 API，界面里没有；
   - 荧光读取不到物镜数值孔径（NA）和浸没介质折射率（理论 PSF 需要）；
   - 去卷积只有 2D 高斯 PSF 一种，没有快速的 Wiener/Tikhonov 档，也没有 3D。
4. **统一方案**：在共享层新建 `vexel/ops/prep/`，放纯函数（`noise`、`background`、`flatfield`、`psf`、`decon`），再加一份界面参数目录。三个包都调用它，界面各取所需的子集。架构测试允许“包 → 共享层”这种导入，所以不违反规则。SEM 的步骤名和数值保持不变（已有闭测用户的测量记录），用金标准回归测试锁住。
5. **去卷积选型**（本机实测，见 §4.3）：
   - **实时 / 产线**：Wiener/Tikhonov 一次 FFT，1024² 约 **2 ms**；或者 FFT 实现的 RL，限 10–15 次迭代，约 25–40 ms。PSF 按机台标定后固定。
   - **质量优先（荧光 z-stack）**：3D RL + TV 正则 + 理论 PSF，20–50 次迭代。64×512² 体积 30 次迭代在 CPU 上约 **1 s**，1024²×100 层估计 15–30 s。不需要 GPU。
   - **Sparse 去卷积**：效果对稀疏结构确实好，但官方代码的许可证**只允许非商业使用**（ODbL-1.0 + 非商业声明）。CPU 上 1024² 约 2–10 s/帧，GPU（只支持 CUDA）约快 30 倍。建议只作为将来的可选研究功能，先做法律评估（许可与专利）。
   - **深度学习（CARE / RLN / N2V 类）**：按显微镜训练，在 Modal 上训练，导出 ONNX，本机用 onnxruntime 推理。这正好符合“安装包不含 torch”的约束。作为第二阶段功能。
6. **现有 SEM 去卷积可以立即提速约 5 倍**：`skimage.restoration.richardson_lucy` 用的是空间域卷积（30 次约 670 ms/MP），改成 rfft 实现后约 74 ms/MP，结果相同。

---

## 1. 范围与方法

- **代码**：`vexel/src/vexel/` 下的 `ops/`、`packs/{droplet,sem,fluo}/`、`ui/`、`engine/stream_executor.py`，以及 `tests/test_architecture.py` 的分层规则。
- **实测机器**：Apple M5 Pro（18 核）、64 GB 内存，Python 3.12，numpy 2.5.4，scipy 1.18.1，scikit-image 0.26.0，全部 CPU。测试图是合成的（随机点 → 高斯模糊 → 泊松噪声）。只用来量耗时，不评价画质。脚本没有进仓库。
- **文献与库**：2026-12-23 网上检索，来源见 §9。没能核实的标为“未核实”。

---

## 2. 现状盘点

### 2.1 代码分三层

| 层 | 位置 | 作用 | 能不能跨模块用 |
| :-- | :-- | :-- | :-- |
| 共享算子注册表 | `ops/registry.py` + `ops/preprocess.py` | 带类型的算子，配方引擎、批量、HTTP、流式执行器都能调用 | 能（注册表全局） |
| 模块包 | `packs/sem/process.py`、`packs/fluo/prep.py`、`packs/droplet/ops.py` | 各模块自己的算法 | 不能 import 别的包（`test_architecture.py` 第 3 条） |
| 界面 | `ui/sem/process_panel.py`、`ui/quick_prep.py`、`ui/fluo/*`、`ui/droplet/*` | 参数表单、一键开关 | 界面可以 import 任何东西 |

另外，SEM 的“校正”类步骤通过 `packs/sem/ops.py` 注册成 `sem.<名字>` 算子，所以**从注册表看**，液滴配方理论上可以调 `sem.denoise`。但名字带模块前缀，参数目录在 SEM 包里，液滴界面也不暴露。荧光的整套分析是一个大算子 `fluo.analyze`，内部自己调 `prep.Prep`，用不了注册表里的预处理算子。

### 2.2 算子总表

图例：✅ 界面可用 · ⚙️ 只能通过配方、命令行或 API 用 · — 没有

| 类别 | 算子 | 代码位置 | 实现 | 主要参数 | 液滴界面 | SEM 界面 | 荧光界面 | 走共享层？ |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| 时间背景 | `preprocess.static_background` | `ops/preprocess.py` | numpy 时间中值（≤64 帧） | mode = absdiff/subtract/divide | ✅（配方固定 absdiff，参数不暴露；实时模式用流式版本） | — | — | ✅ 注册表 |
| 平滑 | `preprocess.gaussian` | 同上 | `scipy.ndimage.gaussian_filter` | sigma | ⚙️ | — | — | ✅ |
| 平滑 | `denoise(method=gaussian)` | `packs/sem/process.py:361` | 同上 | strength | — | ✅ | — | ❌ SEM 自有 |
| 去噪 | `preprocess.median` | `ops/preprocess.py` | `ndi.median_filter` | radius | ⚙️ | — | — | ✅ |
| 去噪 | `denoise(method=median)` | `packs/sem/process.py` | 同上 | strength → 窗口 | — | ✅ | — | ❌ 重复 |
| 去噪 | `denoise(method=nlm)` | 同上 | `skimage.restoration.denoise_nl_means`（fast_mode，h = 0.8σ·strength） | strength | — | ✅（默认，界面标为“慢”） | — | ❌ |
| 去噪 | `denoise(method=bilateral)` | 同上 | `skimage.restoration.denoise_bilateral` | strength | — | ✅ | — | ❌ |
| 多帧平均 | `average_frames / average_files` | `packs/sem/process.py:942` | 相位相关对齐后平均 | align | — | ✅ | — | ❌ |
| 背景 | `preprocess.background_correction` | `ops/preprocess.py` | `skimage.morphology` 顶帽 / 高斯相减 | method, radius, polarity | ⚙️ | — | — | ✅ |
| 背景 | `background`（多项式 / 高斯 / 滚球；相减 / 相除） | `packs/sem/process.py:272` | 带离群剔除的多项式拟合；`skimage.restoration.rolling_ball`（缩小图） | method, size, order, mode | — | ✅ | — | ❌ |
| 背景 | `prep.background`（滚球 / 顶帽 / 高斯） | `packs/fluo/prep.py` | 同上，缩小图后再放大 | radius, method | — | — | ✅（工作流里的“背景半径”） | ❌ 重复 |
| 背景 | `background_surface`（背景像素归一化高斯插值） | `packs/fluo/prep.py` | scipy | sigma | — | — | ✅（测量版本自动用） | ❌ |
| 平场 | `estimate_flatfield / apply_flatfield` | `packs/fluo/prep.py` | 多图中值（去掉细胞）+ 平滑；不是 BaSiC | smooth | — | — | ⚙️ **界面里没有** | ❌ |
| 平场（时间） | `static_background(mode=divide)` | `ops/preprocess.py` | 时间中值相除 | | ⚙️ | — | — | ✅ |
| 偏置 / 暗场 | `subtract_offset / estimate_offset` | `packs/fluo/prep.py` | 0.1 百分位 | offset | — | — | ✅（“自动偏置”勾选框） | ❌ |
| 串扰 / 解混 | `mixing_from_controls / unmix` | `packs/fluo/prep.py` | 最小二乘、伪逆 | 单染对照 | — | — | ✅ | ❌ |
| 通道配准 | `register_channels / apply_shifts` | `packs/fluo/prep.py` | `skimage.registration.phase_cross_correlation`（1/10 像素） | reference, max_shift | — | — | ⚙️（界面没有） | ❌ |
| 扫描伪影 | `line_level / destripe / align_rows` | `packs/sem/process.py` | 逐行中值、傅里叶陷波、行间互相关 | 见 `OPS` | — | ✅ | — | ❌（SEM 专用，合理） |
| 增强 | `local_contrast / multiscale_fusion` | `packs/sem/process.py` | 局部 z-score；三尺度融合 | | — | ✅（只用于分割） | — | ❌ |
| **去卷积** | `deconvolve` + `psf_sigma` | `packs/sem/process.py:567-624` | `skimage.restoration.richardson_lucy`，2D 高斯 PSF（σ 由最陡边缘自动估计），预平滑 + “噪声内变化退回原图”阻尼 | sigma, iterations = 15, damping = 0.5 | — | ✅（一键开关 + 处理链；只用于分割） | **—** | ❌ |
| 显示 | `contrast`（百分位、γ、CLAHE）/ `sharpen` | `packs/sem/process.py` | `skimage.exposure.equalize_adapthist` | | — | ✅（只影响显示） | 有自己的显示映射 | ❌ |
| 质控 | 噪声 σ（差分 MAD） | `sem/process.noise_sigma`、`sem/process.deconvolve` 内联、`fluo/prep.estimate_flatfield` 内联、`fluo/prep.channel_qc` 内联 | 同一个公式 | | | | | ❌ **4 份** |
| 3D 平滑 | 各向异性高斯 | `packs/fluo/seg3d.py:32` | `ndi.gaussian_filter`（按 z 比例） | sigma | — | — | ✅（3D 分割内部） | ❌ |

### 2.3 三个模块的预处理流程

- **液滴**（`packs/droplet/recipes/*.json`）：四个配方第一步都是 `preprocess.static_background(absdiff, 64 帧)`，再接 `segment.circles`。实时模式（`engine/stream_executor.py`）有在线版本：先用开头若干帧建背景，再用环形缓存刷新。界面不提供降噪或去卷积开关，按液滴的成像条件，现在也不需要（见 §5.1）。
- **SEM**（`ui/sem/process_panel.py` + `ui/quick_prep.py`）：处理链完整，分三种角色。
  - correct：参与测量。
  - prep：只用于分割，包括 `local_contrast`、`multiscale_fusion`、`deconvolve`。
  - display：只影响显示。

  一键条有 5 个开关：去条纹、背景、去噪、多尺度融合、反卷积。处理链存在测量记录里，可以重建。
- **荧光**（`packs/fluo/analysis.py` → `prep.Prep.apply`）：顺序固定为偏置 → 平场 → 解混 → 配准 → 背景（滚球）。测量用另一个版本：不截断，不减滚球背景，改减细胞之间的背景面。
  - 界面暴露的只有：自动偏置、相机位深、串扰矩阵、背景半径。
  - z-stack：2D 分析用**最大投影**；3D 分析只做偏置 + 解混。
  - **没有降噪，没有去卷积。**

### 2.4 小结：通用、重复、缺失

| | 内容 |
| :-- | :-- |
| 已经三模块通用 | 只有“机制”是共享的：注册表、配方、批量、来源记录（provenance）。算子本身只有 `preprocess.*` 那 4 个在共享层，而且只有液滴在用 |
| 重复实现 | 噪声 σ（4 份）；滚球 + 缩图加速（SEM、荧光各一份，缩图系数不同：SEM 自己算比例，荧光用 `radius // 12`）；高斯大尺度背景（共享、SEM、荧光各一份）；中值、高斯去噪（共享、SEM）；顶帽（共享、荧光） |
| 缺失 | 荧光：去卷积（2D 和 3D）、降噪、平场界面、配准界面、NA 和折射率元数据；全局：快速去卷积（Wiener/Tikhonov）、理论荧光 PSF（宽场、共聚焦）、3D 去卷积、FFT 版 RL、BaSiC 式平场、光漂白校正（0.9 计划里有，未做） |
| 合理的模块专有 | SEM 的逐行校平、去条纹、行错位校正（扫描伪影）；液滴的时间中值背景（视频）；荧光的串扰解混（多通道） |

---

## 3. 统一方案（架构）

### 3.1 原则

1. 算法写成**纯函数**（numpy 进、numpy 出），放共享层 `vexel/ops/prep/`。包可以 import 共享层，共享层不 import 包，满足 `test_architecture.py` 的第 2、3 条。
2. **界面参数目录也放共享层**。SEM 现在的 `Op/Param` 描述（中文标签、范围、帮助、注意事项、角色 correct/prep/display）已经很好用，把它搬到 `vexel/ops/prep/catalog.py`，三个模块的界面都从这里生成表单。`packs/sem/ops.py` 里“从 Param 生成 pydantic 模型”的代码也一起搬过去。
3. **每个模块只选自己需要的子集**：SEM 保留扫描伪影类步骤（仍放 SEM 包里，登记到目录）；荧光加上平场、去噪、去卷积；液滴只保留时间背景和平滑。
4. **SEM 的数值和步骤名不变**：测量记录里存的是 `Step(op="denoise", params=...)`。重构后用金标准图逐像素比对（容差 1e-5），保证闭测用户的记录可以原样重建。
5. **维度明确**：函数接受 2D `(Y, X)` 或 3D `(Z, Y, X)`，并带体素间距 `spacing=(dz, dy, dx)`。注册成算子时，2D 用 `Scope.FRAME`，3D 用 `Scope.VOLUME`。

### 3.2 建议的模块划分

```
vexel/ops/prep/
  __init__.py
  noise.py       # noise_sigma（差分 MAD，2D/3D）、denoise(median|gaussian|bilateral|nlm|tv)
  background.py  # rolling_ball（带缩图加速）、tophat、gaussian、polynomial、surface（背景像素插值）
  flatfield.py   # estimate（多图中值）、apply、以后加 BaSiC 式低秩估计；offset/dark
  psf.py         # gaussian(σ)、lorentzian(γ)（SEM）、widefield/confocal 理论 PSF（NA、λ、n、体素）
  decon.py       # wiener/tikhonov（一次 FFT）、rl（rfft，2D/3D，可选 TV 正则、加速、非循环边界）
  catalog.py     # Op/Param 描述（从 packs/sem/process.py 搬来）+ pydantic 模型生成
vexel/ops/preprocess.py   # 现有 4 个算子保留；新增 preprocess.denoise / .flatfield / .deconvolve 注册
```

- `packs/sem/process.py`：`denoise / background / deconvolve / psf_sigma / noise_sigma` 改成调用共享函数的薄封装。`OPS` 里的 SEM 专用步骤留在原处，通用步骤从目录引用。
- `packs/fluo/prep.py`：`background / estimate_flatfield / apply_flatfield / subtract_offset` 改调共享函数。`Prep` 增加 `denoise` 和 `decon` 两个可选字段，位置在偏置和平场之后、解混之前：去卷积要在线性、未截断的数据上做。**z-stack 必须先在 3D 上去卷积，再做投影**；对最大投影做去卷积在物理上不对。
- `packs/droplet`：不变，可以选择开放 `preprocess.gaussian`。
- 界面：新建 `ui/prep_form.py`，根据目录生成表单；SEM 的 `process_panel` 和荧光 ② 预处理页共用它。`quick_prep.QUICK_PREP_OPS` 改成每个模块各传一个列表。

### 3.3 各模块应开放的预处理（建议）

| 算子 | 液滴 | SEM | 荧光 2D | 荧光 3D |
| :-- | :-- | :-- | :-- | :-- |
| 时间背景 | ✅ 默认 | — | 时间序列可选 | — |
| 偏置 / 暗场 | — | — | ✅ | ✅ |
| 平场 | 可选（时间中值相除已覆盖） | 背景“相除”已覆盖 | ✅ 新增界面 | ✅ |
| 背景扣除 | — | ✅ | ✅ | ✅（新增 3D 滚球或顶帽） |
| 降噪 | 可选高斯 | ✅ | ✅ 新增 | ✅ 新增（3D 高斯 / TV） |
| 去卷积 | 不开放 | ✅（加快速档） | ✅ 新增（理论 PSF） | ✅ 新增（3D RL） |
| 扫描伪影 | — | ✅ | — | — |
| 串扰 / 配准 | — | — | ✅（配准新增界面） | ✅ |

---

## 4. 去卷积算法研究

### 4.1 背景

成像可以写成 `观测 = PSF ⊛ 真实 + 噪声`。去卷积就是估计“真实”。这个问题病态，所有方法本质上都是在“忠于数据”和“先验/正则”之间取舍。按代价从低到高：

1. **线性一次性**（Wiener、Tikhonov、正则化逆滤波）：一次 FFT，最快，结果可预测；会有振铃，也没法保证非负。
2. **迭代统计**（Richardson–Lucy 及其变体）：针对泊松噪声，结果非负，效果随迭代数提高，同时噪声也被放大，需要提前停止或正则（TV）。
3. **带稀疏或连续性先验的优化**（Sparse 去卷积、TV/Hessian + ADMM 或 Split Bregman）：迭代次数多，能“超出”衍射极限，但依赖先验，样本不稀疏时会产生伪结构。
4. **盲去卷积**：PSF 也要估计。更慢，也更不稳定；PSF 实在拿不到时才用。
5. **深度学习**：需要训练数据。推理快（GPU 上秒级），可能凭空生成结构（hallucination）。

### 4.2 算法对比

耗时：带 † 的是本机实测（CPU，见 §4.3），其余来自文献或项目说明，硬件见注释。

| 算法 | 效果 | 2D 1024² 耗时 | 3D 体积耗时 | 硬件与内存 | 需要 PSF | Python 库与许可证 | 适合 |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| **Wiener / Tikhonov**（一次 FFT） | 中：边缘变锐，有振铃，正则参数 K 要调 | **2 ms †** | 64×512²：**34 ms †** | CPU 足够；内存约 3 倍图像 | 是（可以是参数化 PSF） | numpy / scipy.fft 自己写（BSD）；`skimage.restoration.wiener`（BSD-3） | **产线实时**、预览 |
| 无监督 Wiener（Hunt） | 中，正则自动估计 | 526 ms † | — | CPU | 是 | `skimage.restoration.unsupervised_wiener` | 不想调 K 的离线任务 |
| SEM 厂商方案（参考） | 正则化逆滤波 + 理论 Lorentzian PSF，宽度由聚焦决定 | — | — | — | 是（理论） | 商业（ZEISS ZEN core） | 印证“快速线性方法 + 参数化 PSF”在 SEM 上可行 |
| NIST 盲“部分去卷积”（Linnik PSF） | 中到好；非迭代；作者建议只做部分去卷积 | 一次 FFT 量级 | — | CPU | 不需要（盲估计） | 论文方法，需要自己实现 | SEM、不知道束斑的情况 |
| **RL（rfft 实现）** | 好；非负，适合泊松噪声；迭代多了放大噪声 | 30 次：**74 ms †**（float32） | 64×512² 30 次：**1.07 s †**；1024²×100 估计 15–30 s | CPU 足够；3D float32 约 6–8 倍体积内存（1024²×100 约 3 GB） | 是 | 自己写，scipy.fft（BSD） | **默认质量档**；SEM 批量 |
| RL（skimage 现有实现） | 同上 | 30 次 **670 ms †**；SEM 现有 15 次 + 阻尼 **383 ms †** | — | CPU | 是 | `skimage.restoration.richardson_lucy`（BSD-3） | 现状；建议换成 rfft 版 |
| RL + TV 正则（Dey 2006） | 好到很好；抑制噪声放大，可以多迭代 | 约等于 RL × 1.3 | 约等于 RL × 1.3 | 同 RL | 是 | clij2-fft（BSD-3，OpenCL，只有 3D）；自己写 | 荧光 z-stack 质量档 |
| 加速 RL（Biggs–Andrews 向量外推） | 同 RL，迭代数大幅减少（原文例子 250 次时约 40 倍） | RL 的 1/3–1/10 | 同 | 同 | 是 | MATLAB `deconvlucy` 内置；Python 需自己实现（约 30 行） | 迭代多时；注意没有收敛性证明 |
| 盲 RL / 交替估计 | 不稳定，依赖初值 | RL × 2–3 | — | 同 | 不需要 | 自己写 | 只在没有 PSF 时 |
| **Sparse 去卷积**（Sparse-SIM，Zhao 2022） | 很好（对稀疏、连续结构）：论文称 SIM 等成像分辨率可再提高到约 60 nm；样本不稀疏时有伪结构风险 | 本机代理实现（只有 Hessian 稀疏这一步，100 次）**2.3 s †**；完整流程含 2 倍过采样估计 **5–10 s/帧** | 3D 估计在 CPU 上为分钟级 | 官方 Python 版：CPU（NumPy）或 NVIDIA GPU（CuPy，CUDA）；说明里写 512×512×5 在 GPU 上约**快 30 倍**；MATLAB 版测试过 4–24 GB 显存的卡，也能在 8 GB 内存的 Mac 上无 GPU 运行 | 只需要分辨率/像素比（或有效 NA），第二步 RL 用高斯 PSF 近似 | `sparse-deconv-py`、MATLAB `Sparse-SIM`：**ODbL-1.0，仅限非商业使用**；作者称 Python 版“未充分测试” | 研究型可选功能；**不能直接打包进商业版** |
| **CARE / CSBDeep**（Weigert 2018） | 很好（在训练分布内）：低信噪比恢复、各向同性重建 | GPU 上秒级 | 1024×1024×100：**单 GPU < 20 s**（论文） | 训练需要 GPU，数小时；推理 GPU 或 CPU | 训练对（低质/高质）；不需要显式 PSF | CSBDeep：BSD-3，TensorFlow/Keras | 固定显微镜、批量研究；需要训练数据 |
| **RLN**（Li 2022） | 很好；把 RL 展开成网络，参数约 1.6 万，泛化比纯数据驱动网络好 | 秒级 | 比纯数据驱动网络快 4–50 倍；大体积比传统多视角流程快 4–6 倍 | 论文：TITAN RTX 24 GB 上训练 2–3 h | 训练数据（可以用合成） | 官方仓库 **没有 LICENSE 文件**（TF 1.14），不能直接复用代码；可以按论文自己重新实现 | 3D 荧光的第二阶段 |
| N2V / CAREamics（自监督去噪） | 好（只去噪，不去卷积）；不需要干净标注 | GPU 上秒级 | 同 | 训练需要 GPU | 不需要 | CAREamics：BSD-3（PyTorch） | 低光荧光去噪；放在去卷积之前 |
| DeconvolutionLab2 | RL、RLTV、Tikhonov、FISTA 等 13 种，标准参考实现 | CPU；deconwolf 论文称它在同迭代数下慢 50 倍以上 | — | Java，只有 CPU | 是 | **条款：未经同意不得传播**；Java | 只作为对照基准，不集成 |
| deconwolf（Wernersson 2024） | 很好（宽场），带边界处理，比 DL2 快 | — | 论文：GPU（AMD RX 6700 XT）80 次迭代约 2 s | OpenCL（VkFFT），跨厂商 | 是（自带 PSF 生成） | **GPL-3.0**，C 写的命令行 | 只作为对照或外部工具；GPL 不宜打包 |

### 4.3 本机实测（M5 Pro，CPU，单张，热启动后计时）

| 任务 | 耗时 |
| :-- | --: |
| 2D 1024² 高斯 σ = 1 | 8.5 ms |
| 2D 1024² 中值 3×3 | 73 ms |
| 2D 1024² 双边（SEM `denoise`） | 92 ms |
| 2D 1024² 非局部均值（SEM `denoise` 默认） | 347 ms |
| 2D 1024² TV 去噪（Chambolle） | 231 ms |
| 2D 1024² 滚球 r = 50，**原分辨率** | 5.1 s（所以 SEM 和荧光都先缩图，这一点要保留在共享实现里） |
| 2D 1024² **Wiener 一次 FFT** | **2.1 ms** |
| 2D 1024² RL 30 次，rfft，float32 | **74 ms** |
| 2D 1024² RL 30 次，rfft，float64 | 116 ms |
| 2D 1024² RL 30 次，`skimage.richardson_lucy`（PSF 13×13） | 671 ms |
| 2D 1024² SEM 现有 `deconvolve`（15 次 + 阻尼） | 383 ms |
| 2D 1024² 无监督 Wiener | 526 ms |
| 2D 1024² 稀疏 Hessian（Split Bregman 100 次，Sparse 第一步的代理） | 2.35 s |
| 3D 64×512² 高斯 σ = 1 | 268 ms |
| 3D 64×512² Wiener 一次 FFT | 34 ms |
| 3D 64×512² RL 30 次，rfft，float32 | **1.07 s** |

几点解读：
- rfft 版 RL 比 skimage 版快约 9 倍。原因是 skimage 用 `scipy.signal.convolve`，小 PSF 时会选直接卷积。
- 3D RL 的耗时大致和体素数成正比：1024²×100 是 64×512² 的 6.25 倍，FFT 还要再乘一点对数因子，估计 8–30 s。
- Windows 测试机如果是 4–8 核的普通笔记本，大约要再慢 2–4 倍，仍然在可接受范围内。

### 4.4 Sparse 去卷积专题

- **原理**：分两步。
  1. 带保真项的 Hessian 连续性 + L1 稀疏性优化（Split Bregman 迭代），恢复被衍射截断的高频；
  2. 用 RL 迭代去卷积。

  前提假设是：荧光结构在空间上稀疏，在时空上连续。
- **速度、时间、硬件**（问题里专门问的）：
  - 第一步每次迭代约 10–15 次 FFT，默认约 100 次迭代，常配合 2 倍傅里叶过采样（像素数变成 4 倍）。所以单帧的计算量大约是 RL 30 次的 30–100 倍。
  - 本机 CPU：1024² 第一步约 2.3 s，完整流程估计 5–10 s/帧；时间序列 100 帧要 10–20 分钟；3D 体积为分钟级。
  - GPU：只有 CUDA（CuPy），官方说明称约快 30 倍。Mac 用不了，Windows 需要 NVIDIA 卡，显存 4 GB 起，大图或 3D 要 12–24 GB（官方测试平台）。
  - 内存：过采样后，float32 单帧中间变量约 20 份 × 4 倍像素，1024² 时约 300–400 MB。
- **参数**：保真度、稀疏度、连续性权重、迭代数、是否过采样、背景估计模式。参数对结果影响大，需要按样本类型调，不适合“一键”。
- **许可证（关键）**：官方 MATLAB 和 Python 实现都写明“只能用于非商业用途”（ODbL-1.0）。Vexel 有商业客户，**不能打包或引用这份代码**。按论文自己重新实现（clean-room）能不能用于商业，要看算法本身有没有专利（作者单位是北京大学，相关专利情况**未核实**），需要法律确认。
- **结论**：对 Vexel 的第一批用户（半导体 SEM、液滴视频）没有用处。Sparse 的先验针对荧光超分辨。对荧光科研用户有吸引力，但许可、计算成本和伪结构风险都高。建议放在路线图末尾，作为“研究型可选插件”（插件接口已有，见 `docs/plugin_interface.md`），由用户自己安装、自己承担许可。

### 4.5 GPU 实现与 Vexel 的约束

约束：
- 桌面安装包不含 torch 和 tensorflow；
- 用户多数是 Apple Silicon Mac（没有 CUDA）和 Windows 笔记本（不一定有 NVIDIA 卡）；
- 应用已经带 onnxruntime（Mac 上有 CoreML 执行提供器）；
- GPU 训练在 Modal 云端。

| 库 | 后端 | 许可证 | 去卷积能力 | 对 Vexel 的意义 |
| :-- | :-- | :-- | :-- | :-- |
| pyclesperanto | OpenCL / CUDA / Metal | BSD-3 | 有 FFT 卷积/去卷积示例（具体函数名**未核实**） | 唯一同时支持 Metal 和 CUDA 的 BSD 选项；可以作为可选加速环境 |
| clij2-fft | OpenCL | BSD-3 | 3D RL + TV + 非循环边界（2D 去卷积未实现） | 荧光 3D 的 GPU 候选；macOS 上 OpenCL 已被弃用但仍能用 |
| RedLionfish | OpenCL（Reikna），失败时回退 CPU | Apache-2.0 | 3D RL，分块 | 作者自己说 GPU 有时不比 CPU 快 |
| cuCIM | CUDA | Apache-2.0 | `richardson_lucy`（CuPy 实现） | 只有 NVIDIA，Mac 不可用 |
| pycudadecon | CUDA | MIT | 3D RL、光片 deskew | 只有 NVIDIA，不支持 macOS |
| deconwolf | OpenCL（VkFFT） | GPL-3.0 | 宽场 RL，自带 PSF | 有 GPL 义务，只作外部工具或对照 |
| onnxruntime（已有） | CPU / CoreML / CUDA / DirectML | MIT | 运行 DL 模型；RL 本身也能写成 ONNX 图（DFT 算子，opset 17），但 CoreML 未必支持，需要实测 | DL 去卷积和去噪的推理通道 |

**判断**：按实测，CPU + rfft 已经覆盖产线（Wiener 2 ms，RL 10–15 次约 30 ms）和单个 z-stack（秒级）。GPU 只在“大量 3D、大体积”时才值得做。所以 **GPU 不进第一期**。第一期用 `scipy.fft(workers=-1)` 和 float32。如果以后需要 GPU，做成和荧光可选模型一样的独立环境（`$VEXEL_HOME/.../envs/`），首选 pyclesperanto（Metal + CUDA + OpenCL，BSD-3）。

### 4.6 PSF 从哪里来

| 模块 | PSF 模型 | 参数来源 | 现状 |
| :-- | :-- | :-- | :-- |
| SEM | 高斯（已有）或 Lorentzian（ZEISS 采用，拖尾更长，更接近背散射晕） | 从最锐利的边缘自动估计 σ（`psf_sigma`，已有）；产线上按机台、电压、工作距离标定一次后固定 | 已有高斯 |
| 荧光宽场 | 理论 3D 宽场 PSF（Born–Wolf 或 Gibson–Lanni） | NA、发射波长、浸没介质和样品折射率、体素尺寸 | **没有**：波长能读到，NA 和折射率读不到 |
| 荧光共聚焦 | 激发 PSF × 发射 PSF（含针孔） | 同上 + 激发波长、针孔 | 没有 |
| 实测 | 微珠图提取、平均 | 用户提供 | 没有（可以在 ② 预处理加“从微珠图提取 PSF”） |
| 液滴 | 不需要 | — | — |

需要补的元数据：从 CZI、ND2、LIF 读取物镜 NA、浸没介质、针孔（bioio 的元数据里有）。读不到时让用户在 ② 预处理里选物镜。

---

## 5. 按场景的建议

### 5.1 工业产线、实时

**SEM 在线量测（半导体）**
- 时间预算：SEM 扫一帧通常要 0.1–10 s，软件每张图有几百毫秒的余量，比“视频实时”宽松得多。
- 推荐：
  - 默认：**Tikhonov/Wiener + 标定好的固定 PSF**（高斯或 Lorentzian）。2 ms/MP，结果确定，参数随配方保存，便于审计。
  - 需要更锐时：**rfft RL，固定 10–15 次迭代**，加现有的阻尼，约 25–40 ms/MP。
- 原则：
  - 去卷积**只用于分割**（SEM 现在就是这样，`deconvolve` 属于 prep 角色）。CD、线宽这类测量仍在校正图上做，因为去卷积会改变边缘轮廓，影响阈值法得到的线宽。
  - 参数固定在配方里，不在产线上自动估计（`psf_sigma` 只用于标定阶段），保证同一批次结果可比。
  - 质控：在配方的 QC 里记录处理前后的噪声 σ 比值，超过阈值时报警（噪声被放大）。
- 不推荐：Sparse（慢，先验不适合 SEM）、盲去卷积（不稳定）、DL（需要按机台训练和验证，第一期不做）。

**液滴视频（微流控，10²–10⁴ fps）**
- **不做去卷积。** 液滴直径几十像素，PSF 只有 1–2 像素，对称模糊基本不改变 50% 边缘的位置，对计数和直径影响很小。帧率太高，逐帧迭代算法跟不上；实时模式本来就靠丢帧和隔帧处理在追赶。
- 保留时间中值背景，可选 `preprocess.gaussian`（8 ms/MP）。
- 荧光液滴信号弱时，用“沿轨迹多帧平均强度”提高信噪比（已有追踪），比逐帧去卷积更有效。
- 实在要锐化时，只能用 Wiener（2 ms），而且只用于检测。

### 5.2 质量优先（科研）

**荧光 z-stack（共聚焦或宽场）**
- 推荐：**3D RL + TV 正则 + 理论 PSF**，20–50 次迭代（可以用加速版减少迭代），非循环边界（避免边缘振铃）。CPU 上单个体积几秒到半分钟，后台运行，显示进度。
- 顺序：偏置 → 平场 → **3D 去卷积** → 解混 → 配准 → 投影或 3D 分割。测量用的版本也走去卷积，但必须保留线性和不截断，并在报告里写明“强度经过去卷积”。
- 2D 单层荧光图：2D RL 加理论 PSF 的焦面截面，作用有限（离焦光没法在 2D 去掉）。默认关闭，只在用户需要分开紧贴的点时打开。
- 大体积（超过内存的 1/4）：按 z 方向分块，块之间重叠一个 PSF 的半宽，用 dask `map_overlap`。

**SEM 离线批量（质量优先）**
- rfft RL 20–30 次 + 阻尼，或者以后加“PSF 自动估计 + RL”。约 0.1 s/MP，批量 1000 张约 2 分钟。

**低信噪比活细胞、时间序列（第二阶段）**
- DL 恢复：按显微镜采集低质/高质配对，或用合成数据，在 Modal 上训练 CARE 或 RLN 结构的网络，导出 ONNX，本机 onnxruntime 推理。这和现有 DL 平台（D1–D7）同一条路线。
- 必须保留“原图 / 恢复图”卷帘对比，报告里写明使用了模型（模型卡），并提示可能生成不存在的结构。
- 只去噪时：N2V 类自监督（CAREamics，BSD-3），不需要干净图。

### 5.3 推荐汇总

| 场景 | 默认算法 | 备选 | 硬件 | 单张耗时（本机） |
| :-- | :-- | :-- | :-- | :-- |
| SEM 产线 | Tikhonov/Wiener + 标定 PSF | rfft RL 10–15 次 | CPU | 2–40 ms/MP |
| SEM 交互、批量 | rfft RL 15–30 次 + 阻尼（现有算法换 FFT） | Wiener 预览 | CPU | 40–100 ms/MP |
| 液滴视频 | 不做去卷积；时间背景 + 可选高斯 | Wiener（只用于检测） | CPU | ≤ 10 ms/帧 |
| 荧光 2D | 默认关；需要时 2D RL + 理论 PSF | Wiener | CPU | < 0.1 s |
| 荧光 z-stack | 3D RL + TV + 理论 PSF | 加速 RL；GPU（pyclesperanto 可选环境） | CPU（GPU 可选） | 1–30 s/体积 |
| 低信噪比研究 | DL（CARE/RLN 类，ONNX） | N2V 去噪 + RL | 训练用 Modal GPU；推理用 CPU 或 CoreML | 秒级 |
| 超分辨研究 | 暂不提供 | Sparse（插件，用户自行安装，许可自负） | NVIDIA GPU | 每帧秒级到分钟级 |

---

## 6. 分步实施计划

工期按一个人估算。每步都要跑 `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -p no:cacheprovider` 相关测试和 `tests/test_architecture.py`。

| 步骤 | 内容 | 验收 | 工期 |
| :-- | :-- | :-- | :-- |
| **P1 共享层抽取** | 新建 `vexel/ops/prep/{noise,background,flatfield}.py`，把 4 份噪声 σ、2 份滚球、3 份高斯背景、2 份中值/高斯/顶帽合并；SEM、荧光、`ops/preprocess.py` 改调共享函数 | SEM 金标准图逐像素一致（容差 1e-5），覆盖所有 `OPS` 默认参数和 3 组非默认参数；荧光 `test_fluo*` 全部通过；架构测试通过 | 3–4 天 |
| **P2 FFT 去卷积核心** | `psf.py`（高斯、Lorentzian）+ `decon.py`（Wiener/Tikhonov、rfft RL 2D/3D、TV 正则选项、非循环边界）；SEM `deconvolve` 内部换成 rfft RL | SEM `deconvolve` 结果和旧版的差异只来自卷积边界方式（报告差异的统计）；1024² 15 次 ≤ 80 ms；Wiener ≤ 5 ms；合成图上 RL 的 PSNR 不低于 skimage 版 | 3 天 |
| **P3 SEM 快速档** | 目录里的 `deconvolve` 加 `method = rl / wiener` 和 `psf = gaussian / lorentzian`；产线配方可以固定 σ；QC 记录噪声放大比 | 旧记录（没有 method 字段）按 rl/gaussian 重建，数值一致；`vexel batch` 能用 Wiener 档 | 2 天 |
| **P4 共享参数目录与表单**（2026-12-24 完成，未提交，见 6c） | `catalog.py` + `ui/prep_form.py`；SEM 处理面板改用它（外观不变）；`QUICK_PREP_OPS` 按模块传入 | SEM 界面测试全部通过；截图对比没有变化 | 3 天 |
| **P5 荧光预处理补齐** | 读取 NA、浸没介质、针孔元数据；理论宽场/共聚焦 PSF；`Prep` 加降噪和 3D 去卷积（放在投影之前）；② 预处理页加平场、配准、降噪、去卷积开关；“从微珠图提取 PSF” | 合成 z-stack（已知 PSF + 泊松噪声）去卷积后，与真值的相关性提高、点源半高宽变小；64×512² 30 次 ≤ 2 s；测量版本保持线性（测试：总强度守恒在 2% 以内） | 1.5–2 周 |
| **P6 大体积与可选 GPU**（按需） | dask 分块 + 重叠；可选的 pyclesperanto 独立环境（和荧光模型环境同样的机制） | 1024²×100 内存峰值 < 4 GB；GPU 不可用时自动回退 CPU，结果误差 < 1e-3 | 1 周 |
| **P7 DL 恢复**（第二阶段） | 在 DL 平台上加“恢复”任务类型：CARE/RLN 类网络，在 Modal 上训练，导出 ONNX，本机推理；模型卡里写训练数据和适用的显微镜 | 留出数据上的 SSIM/PSNR 优于 RL；ONNX 在 CPU 上推理 512²×32 < 10 s | 2–3 周 |
| **P8 Sparse**（待定） | 先做法律评估（许可与专利）；通过后才作为插件 | — | — |

---

## 6a. P1–P2 实施记录（2026-12-23，未提交）

- 新增共享层 `src/vexel/ops/prep/`：
  - `noise.py`：`noise_sigma`、`robust_range`、`denoise`；
  - `background.py`：块平均缩放、`blur_large`、`polynomial_surface`、`rolling_ball_scaled`、`background_under`、`background_surface`、`tophat_subtract`；
  - `flatfield.py`：偏置与平场；
  - `psf.py`：高斯、Lorentzian、`edge_sigma`、`otf`；
  - `decon.py`：`wiener`、`richardson_lucy`，2D/3D，edges 可选 reflect/circular/zero/noncirculant，可选 TV。
- SEM（`packs/sem/process.py`）、荧光（`packs/fluo/prep.py`）、`ops/preprocess.py` 改为调用共享函数，原来的函数名保留为别名，其他文件不用改。
- 实际合并的是算法相同的几份：噪声 σ 4 份、中值和高斯去噪、块缩放辅助函数。
- 名字相近但数值不同的估计器（SEM 的灰度缩放滚球与荧光的抽样滚球、三种“高斯背景”、两种顶帽）作为不同名字的共享函数并列保留。合成一个会改变已有结果，需要另行决定。
- 金标准：60 个用例（SEM 去噪、背景、反卷积和整条处理链；荧光偏置、平场、背景、质控、串扰、Prep；共享算子），迁移前后**逐像素相同**（最大差 0）。指纹存在 `tests/golden/prep_golden_v1.json`，由 `tests/test_prep_shared.py` 检查。
- SEM 反卷积的实现版本：
  - 步骤参数 `impl`，表单和报告里不显示；
  - 没有这个参数的旧记录按 1 重建（scikit-image RL）；
  - 新建的步骤（`process.step()`、命令行、处理面板、测量面板的“添加预处理步骤”、配方算子）写入 2（FFT RL，边缘镜像）；
  - 漏掉的创建路径会退回 1，所以不会悄悄改变旧结果。
- 实测（M5 Pro，CPU）：
  - SEM 反卷积 15 次：1024² 从 457 ms 降到 94 ms（4.9 倍），2048×1536 从 1456 ms 降到 260 ms（5.6 倍）；
  - Wiener：1024² 为 3.7 ms（含镜像填充）；
  - 3D RL 30 次：64×512² 为 2.3 s（noncirculant 2.5 s，加 TV 7.1 s），100×1024² 为 12.6 s（加 TV 47 s）；
  - TV 的散度计算还可以优化。
- 版本 2 与版本 1 的差异（占灰度范围的比例，1024²，15 次）：离边缘 0–5 px 最大 0.90（版本 1 是零边界，有亮暗边）；5–10 px 最大 0.13；10–20 px 最大 0.011；20 px 以外小于 1e-4；40 px 以外为 0。

## 6b. P3、P5 实施记录（2026-12-23，未提交）

P3，SEM 快速反卷积：

- `deconvolve` 增加两个选项：
  - `method`：`rl`（Richardson–Lucy，默认）或 `wiener`；
  - `psf`：`gaussian`（默认）或 `lorentzian`。洛伦兹宽度按半高宽与 σ 对齐：γ = 2.355/1.533 × σ。
- 新增 `balance`（Wiener 正则）。填 0 时自动取 10 ×（相对噪声）²，范围 1e-3–1。用默认阻尼时，这样算出的锐度与 RL 15 次相当。
  - Wiener 用拉普拉斯正则，保持平均灰度。
  - Wiener 不做 RL 前的预平滑。
- 产线配方可以固定 σ：σ > 0 时不再从图像估计。
- 旧记录没有这些字段，按 rl/gaussian 重建，数值不变。
- 测量算子（`sem.particles` 等）新增 `prep` 参数，存放测量自己的预处理步骤。
  - 设了 prep 时，QC 记录 `prep_noise_ratio`：预处理后与原图的像素噪声之比。批量结果里这一项显示为 `prep_noise_ratio.max`。
- 行为变化：`record.batch_recipe` 现在会把窗口里启用的“分割前”（prep）步骤带进批量配方，例如反卷积和局部对比度。以前这些步骤在批量里被丢掉，所以以前从窗口批量跑出的结果与窗口里的不一致。

P5，荧光预处理：

- 读取光学参数：
  - 来源为 OME-TIFF 的 XML，以及 bioio（CZI/ND2/LIF）的 OME 模型；
  - 读取的字段：NA、浸没介质、折射率、物镜倍数、针孔大小、成像方式；
  - 结果存在 `FluoImage.optics`。
- `io.read_optics` 补全缺失值，并在 `known` 里列出哪些来自文件。缺失时的默认值：
  - NA：干镜 0.8，浸没镜 1.3；
  - 折射率：按浸没介质取，什么都不知道时按空气；
  - 成像方式：宽场；
  - 针孔：1 AU。针孔若以 µm 给出且知道物镜倍数，则换算成 AU。
- 理论 PSF（`ops/prep/psf.py`），采用标量衍射加非傍轴离焦，不含像差：
  - `widefield_psf`；
  - `confocal_psf`：激发 PSF × 经针孔积分的发射 PSF。
  - 实测宽度与教科书公式相符：NA 1.4 油镜、520 nm 时，横向半高宽 0.19 µm，轴向 0.49 µm；共聚焦轴向 0.35 µm。
  - PSF 大小取三倍轴向宽度、宽场光锥的范围，但最多 25 层 × 33 像素，且不超过堆栈的一半。
- 珠子 PSF：`psf.bead_psf` 与 `fluo.restore.psf_from_beads`。
  - 先找孤立、未饱和的亮点，再按质心做亚像素对齐，然后平均，最后扣除边缘背景。
  - 界面上的“从珠子图生成…”把结果存为 TIFF，并改用这个文件。
  - 也可以直接选用其他软件生成的 PSF 文件（2D 或 3D TIFF）。
- 流程：偏置 → 平场 → 降噪 → 反卷积 → 投影 → 串扰 → 配准 → 背景。
  - z-stack 先在三维中复原再投影，二维图像使用焦平面 PSF。
  - 实现在 `Prep.apply(restore=…)` 和 `fluo/restore.py`。
  - `run_3d` 在逐层校正后对整个堆栈复原。
- 分割与测量（默认决定）：
  - 分割用降噪、反卷积后的图像；
  - 测量用校正后、未复原的图像；
  - 勾选“测量也用降噪/反卷积后的图像（高级）”才在复原后的图像上测量；
  - 处理日志会写明测量用的是哪一版。
- 界面：② 预处理页新增“校正与复原”一组，包括：
  - 平场（选平场图）；
  - 通道配准（选参考通道）；
  - 降噪方式与强度；
  - 反卷积方式与迭代次数；
  - PSF 来源（理论 / 文件 / 从珠子图生成）；
  - 物镜参数，文件里有就自动填入，缺哪些会提示；
  - 高级测量开关。
  - 代码在新文件 `ui/fluo/prep_panel.py`，`fluo_window.py` 为 613 行。
- 实测（M5 Pro）：
  - 3D RL 30 次，64×512²，宽场 PSF 15×33×33：1.84 s。镜像填充在 z 方向保持一个核宽，y、x 方向减为半个核宽（`RL_PAD`）；全部一个核宽时为 2.0 s。
  - z 方向也减半能到 1.6 s，但薄堆栈会丢 6.5% 的光，误差也变大，所以没有采用。
  - 合成堆栈（24 层）上，平均误差从 19.4 降到 12.2，轴向边缘陡度从 4.1 恢复到 7.4（真值 7.7），总强度变化 1%。
- 限制：
  - 批量的二维模式由批量引擎先投影或取层，所以反卷积是对投影图做的二维反卷积；只有“三维”批量会在投影前做三维反卷积。
  - 批量读入时没有发射波长，只能从通道名里的染料名或激光线推断，否则按 520 nm。窗口发起的批量会带上当时使用的 NA、浸没介质和成像方式。
  - Wiener 在这张合成图上分出 14 个细胞，真值是 12，略多。RL 正确。
- 复查后的修正（未提交）：
  - 复原 z-stack 时，自动偏置改从堆栈各层估计，和 `run_3d` 一样。以前用最大投影的暗部估计，比真实偏置高，合成堆栈上 78% 的体素在反卷积前被截成 0；现在是 0.2%。
  - 通道名里的染料名会给出激发、发射波长：DAPI 358/461 nm，Cy5 649/670 nm，Alexa Fluor 568 578/603 nm 等。以前没有元数据时一律按 520 nm。顺序是：元数据，染料名，名字里的激光线，最后才是 520 nm。
  - PSF 文件会读取自己的像素大小和 z 间距（ImageJ 或 OME 标定），与图像不同（相差超过 5%）时重采样到图像的体素。重采样以 PSF 中心为准，横向按像素面积平均，z 向逐层取样。重采样结果与直接按目标体素计算的 PSF 半高宽相差不到 6%。文件没有标定时照旧按图像的体素，并在日志里写明。
- 四个小问题的修正（未提交）：
  - 重放记录时，先找平场图和 PSF 文件，再开始计算。查找顺序：命令里给的位置（`vexel fluo rerun --flat/--psf`，或 `replay(flat=, psf=)`），记录里的路径，记录旁边同名的文件。都找不到时直接报错，并说明用哪个参数给出新位置。以前会在计算中途因找不到文件而失败。
  - 换一张图时，如果之前选的平场图与新图大小或通道数不符，平场校正自动关闭，并在旁边写明原因。
  - 改标注后重新测量，直接用这次运行的测量图（`Result.meas_base`），数值与原运行一致，也不再重算反卷积。没有这份图的旧结果，按与运行相同的方法重建。
  - 多色珠子图每个通道各生成一个 PSF，存进同一个多通道 TIFF；反卷积时第 i 个通道用第 i 个 PSF。PSF 文件的通道数必须是 1，或与图像相同。
  - 双光子：新增理论 PSF，为红外激光波长处激发 PSF 的平方，不经针孔。元数据里的激发波长低于 680 nm 时，按两倍计算激光波长。NA 1.0 水镜、920 nm 时，横向半高宽 0.34 µm，轴向 1.31 µm，与 Zipfel 2003 的 0.36 / 1.28 µm 相符。以前双光子按共聚焦处理。成像方式下拉框新增“双光子”。
- 再次复查后的修正（未提交）：
  - PSF 文件改为按轴分别重采样，并且只算到堆栈需要的大小为止。以前把 65×129×129 的 PSF 放大到细一倍的体素要 2.6 s、峰值内存 4.5 GB，而且每个通道都要算一次；现在 0.02 s、整个进程 173 MB。离 PSF 边缘一个体素以内，结果与以前完全相同；最外一圈改为向 0 过渡。
  - 重放时，如果给了 `--flat` 或 `--psf`，而这个结果当初没有用平场图或 PSF 文件，现在会拒绝，而不是悄悄加上这一步校正。

## 6c. P4 实施记录（2026-12-24，未提交）

- 新增 `src/vexel/ops/prep/catalog.py`（共享层，不导入任何模块包或界面）：
  - `Param`：名称、中文标签、类型（choice/float/int/bool/model）、默认值、范围、步长、说明、是否隐藏、新建步骤写入的值；`unit` 从标签末尾的括号读出（“尺度（像素）”→“像素”）。
  - `Op`：名称、标签、角色（correct/prep/display）、参数、说明、注意事项、`modules`（哪些模块的表单提供它）、`dims`（2 = (Y, X)，3 = (Z, Y, X)）、`source`（基于哪个共享函数）。`defaults / fresh / resolve` 从 SEM 原样搬来；`bind(func)` 把模块自己的函数接上。
  - `CATALOG`：基于共享函数的三个步骤 `background`、`denoise`、`deconvolve`，标签、选项、范围与 SEM 原来完全相同（记录里的参数名不变），目前 `modules=("sem",)`、`dims=(2,)`。
  - `params_model()`：从 `Param` 生成配方引擎的 pydantic 参数模型，从 `packs/sem/ops.py` 搬来（那边保留别名 `_params_model`）。
  - `ops_for(module, ndim)`：某个模块、某种维度可用的共享步骤。
- `packs/sem/process.py`：`Op` 就是目录的 `Op`；`Param` 是目录 `Param` 的子类，只多一个 `model_choices()`（列出已导入的模型，要用 `runtime.model_store`，所以不放进共享目录）。`OPS` 保留，三个共享步骤用 `CATALOG[...].bind(...)` 接入，扫描伪影类（逐行校平、傅里叶去条纹、行错位）、局部对比度、多尺度融合和两个显示步骤仍定义在 SEM 包里。所有调用 `process.OPS / Param / Op` 的地方不用改。
- 新增 `src/vexel/ui/prep_form.py`：`PrepForm` 按 `Op` 在 `QFormLayout` 里生成表单（下拉、勾选、整数/小数框，单位放在框内，说明作为提示，隐藏参数不显示），`values()` 读回设置；`param_label`、`make_input`、`input_value` 也在这里（`ui/sem/common.py` 从这里导入 `param_label`）。
- SEM 图像增强页的步骤设置改用 `PrepForm`（`ui/sem/process_panel.py` 的 `_step_form()`）；控件、顺序、步长、小数位、单位与以前一致。
- `ui/quick_prep.py`：`QUICK_PREP_OPS` 删除，`QuickPrepStrip(ops, parent)` 由模块传入按钮列表；SEM 的列表是 `ui/sem/common.py` 的 `SEM_QUICK_PREP_OPS`（内容不变）。
- 验收：
  - 截图：SEM 打开示例图 → 图像增强页（一键预处理）→ 专家模式加 6 个步骤（去噪、背景校平、反卷积、逐行校平、多尺度融合、对比度）逐个选中 → 打开一键降噪，中英文各 14 张。中文 14 张改前改后逐像素相同；英文 13 张逐像素相同，1 张只差状态栏上限时消失的“Processing done”提示（截图时机不同），面板本身相同。
  - 英文界面检查没有 MISSING；`en.json` 未改（所有标签文字不变）。
  - 窗口跨文件状态（`test_window_state_shared_across_files_does_not_grow`）SEM 部分改前改后都是 208。
- 还没做：液滴还没接入（荧光见下面“荧光接入”）。接入时在 `CATALOG` 里加条目、`modules` 写上模块名即可，SEM 的条目不用动。

### 荧光接入（2026-12-24，未提交）

荧光细胞 ② 预处理 →“校正与复原”的降噪和反卷积改为来自共享目录，输入框由共享表单生成。

- `CATALOG` 新增两个条目，`modules=("fluo",)`，`dims=(2, 3)`，角色 `prep`（只用于分割，测量默认用校正后的原图）：
  - `fluo_denoise`：`denoise`（关 / 高斯 / 中值 / 非局部均值）、`denoise_strength`（0.2–5，步长 0.1）。z-stack 逐层计算。
  - `fluo_deconvolve`：`decon`（关 / Richardson–Lucy / Wiener）、`decon_iterations`（1–200 次）、`decon_tv`（隐藏）、`psf_source`（理论 / PSF 文件）。
  - 参数名就是荧光分析 `Settings` 里的键。所以表单读回的值直接写进 `Settings`，记录、批量设置和 `Settings.to_dict` 的键都不变。
  - 标签、选项顺序、范围、步长、提示和以前的 ② 页一样。迭代次数的单位“次”写在标签末尾（“迭代次数（次）”），共享表单的单位表加了“次 / iterations”。
- 为什么另立条目，不在 SEM 的 `denoise` / `deconvolve` 上加 `"fluo"`：
  - 两边的选项不同：荧光有“关”，没有双边；强度范围不同；反卷积没有束斑形状、σ、噪声抑制。
  - 荧光的参数名是 `Settings` 的键，SEM 的是步骤参数。
  - 合并就得改 SEM 的条目，SEM 记录会重放不出来。SEM 的三个条目一个字没改，`ops_for("sem")` 仍是那三个。
- `ui/prep_form.py`：
  - `PrepForm` 可以不带布局创建。
  - 新增 `inputs(op, values)`：只生成输入框，不加行，由页面自己排。荧光把方法和强度放在同一行，反卷积方法和迭代次数放在同一行，PSF 来源放在 PSF 那一行。
  - 新增 `set_values(values)`：把记录写回输入框，未知选项选第一个，和原来一样。
  - 新增函数 `set_input`。
  - `show()` 没改，SEM 照旧。
- `ui/fluo/prep_panel.py`：
  - 两个 `PrepForm` 生成降噪和反卷积的输入框，控件属性名不变（`denoise_combo`、`denoise_spin`、`decon_combo`、`decon_iter`、`psf_combo`）。
  - `current_settings` 把 `values()` 写进 `Settings`；`_prep_from_settings` 用 `set_values()` 写回。
  - 显隐逻辑（迭代次数只在 RL 时显示，PSF 按钮和物镜行的可用状态）不变。
- 没有放进目录的控件和原因：
  - 平场校正（勾选 + 平场图）：要选文件，换图时还要检查尺寸和通道数。
  - 通道配准（勾选 + 参考通道）：选项是当前图像的通道名，每张图不同。
  - PSF 文件、从珠子图生成：要选文件、要计算，结果是文件路径。
  - 物镜（NA、浸没介质、成像方式）：默认值从图像元数据读出；`Settings` 里为空表示“按文件”。而且只有理论 PSF 且开启反卷积时才写进 `Settings`。目录的参数要有固定默认值，放不进去。
  - “测量也用降噪/反卷积后的图像”：它决定测量用哪张图，同时管降噪和反卷积两步，不是哪一步的参数。
  - TV 正则（`decon_tv`）：`Settings` 里有，但 ② 页一直没有输入框。目录里登记了，标成隐藏：表单不显示，也不读回，保持默认 0；记录和批量设置照样可以写它。是否在页面上加输入框，另行决定（加了页面就变了）。
  - Wiener 正则：荧光的 Wiener 按图的噪声自动设定，`Settings` 里没有这个键。加进去会改变 `to_dict` 的键，所以没加。在条目说明里写明了“按图的噪声自动设定”。
- 验收：
  - 截图：示例图 → 选“细胞”工作流 → ② 预处理，7 种状态。状态分别是默认、高斯降噪、RL 10 次、Wiener、PSF 文件、写回一条记录（非局部均值、RL 50 次、NA 1.4 油浸共聚焦、测量用复原图）、写回空记录。中英文各存整窗口和“校正与复原”分组两张图，改前改后逐像素相同。每种状态的 `current_settings().to_dict()`、显隐、可用状态、提示、选项文字、范围也逐项相同。
  - `scripts/ui_screenshots.py`（三个窗口各 5 种状态，中英文）：荧光、SEM 改前改后逐像素相同。液滴 `3_analyzed` 只差结果文件夹名里的时间戳，液滴没用到改动的文件。
  - 测试：
    - `test_prep_catalog.py` 新增两项：荧光条目和 `Settings` 的键、默认值以及 `restore` 接受的选项一致；`PrepForm.inputs / set_values / values` 不带布局时正常。
    - `test_fluo_gui.py` 新增一项：记录写进 ② 页再读回，值和键不变，TV 保持默认，迭代次数和 PSF 按钮的显隐正确。
    - SEM 那一项改为只遍历 `ops_for("sem")`。
  - 英文界面检查没有 MISSING；`en.json` 加了 6 条（新标签和条目说明）。`ui/fluo_window.py` 没改（617 行）。

## 7. 风险与需要拍板的事

1. **SEM 数值兼容**：P1 和 P2 会碰到闭测用户正在用的处理链。P1 必须逐像素一致；P2 把 skimage RL 换成 rfft RL，在边界附近会有微小差异。要决定的是：旧记录重建时保留旧实现（多一份代码），还是接受差异并在记录里写版本号。**建议**：旧记录走旧实现，新记录默认新实现，步骤里记录 `impl` 版本。
2. **Sparse 去卷积许可**：官方代码只允许非商业使用。要不要做、做之前要不要找法律评估，需要决定。
3. **荧光去卷积后的强度测量**：RL 大体保持总强度，但会改变局部分布。共定位、CTCF 这类指标要不要允许在去卷积图上测量？**建议**：默认分割用去卷积图、测量用未去卷积的校正图（和 SEM 一样），高级选项里才允许改。
4. **GPU**：第一期不做（CPU 已经够用）。如果荧光用户大量处理大体积再启动 P6。
5. **macOS OpenCL 已弃用**：如果以后走 GPU，优先选有 Metal 后端的 pyclesperanto，不依赖 OpenCL。

## 8. 附：现有代码里值得保留的设计

- SEM 处理链分“校正 / 分割预处理 / 显示”三种角色，去卷积只影响分割。这个设计应推广到荧光。
- SEM 去卷积的阻尼（预平滑 + 把噪声范围内的变化退回原图），实际上是一种简化的正则，产线上可以继续用。
- 滚球先缩图再算（原分辨率 5 s → 缩图后约 0.1 s），共享实现里要保留。
- 荧光把“分割版本”和“测量版本”分开，测量版本不截断、背景对称。去卷积加进来后要保持这一点。

## 9. 来源（访问日期均为 2026-12-23）

- Zhao W. et al., Sparse deconvolution improves the resolution of live-cell super-resolution fluorescence microscopy, *Nat Biotechnol* 40, 606–617 (2022)：https://www.nature.com/articles/s41587-021-01092-2 （补充材料表 5 有计算时间，文件超过 10 MB，没有读到）
- sparse-deconv-py（官方 Python 版，v0.3.0，CPU NumPy / GPU CuPy，“~30 倍”，ODbL-1.0 非商业）：https://github.com/WeisongZhao/sparse-deconv-py
- Sparse-SIM（MATLAB 版，已停止维护，测试平台与显存，ODbL-1.0 非商业）：https://github.com/WeisongZhao/Sparse-SIM ；MathWorks File Exchange：https://www.mathworks.com/matlabcentral/fileexchange/108214-sparse-sim
- Li Y. et al., Incorporating the image formation process into deep learning improves network performance（RLN），*Nat Methods* 19, 1427–1437 (2022)：https://pmc.ncbi.nlm.nih.gov/articles/PMC9636023 ；代码（没有 LICENSE 文件，TF 1.14，训练 2–3 h）：https://github.com/MeatyPlus/Richardson-Lucy-Net
- CSBDeep / CARE（BSD-3；1024×1024×100 单 GPU < 20 s，出自 CARE 论文）：https://github.com/CSBDeep/CSBDeep ，https://pypi.org/project/csbdeep/
- CAREamics（N2V 等，PyTorch，BSD-3）：https://pypi.org/project/careamics ，https://careamics.github.io/0.1
- Wernersson E. et al., Deconwolf enables high-performance deconvolution of widefield fluorescence microscopy images, *Nat Methods* 21, 1245–1256 (2024)：https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11239506/ ；代码（GPL-3.0）：https://github.com/elgw/deconwolf
- DeconvolutionLab2（Sage et al., *Methods* 115, 28–41, 2017；使用条款）：https://bigwww.epfl.ch/deconvolution/deconvolutionlab2/
- RedLionfish（Apache-2.0，OpenCL）：https://github.com/rosalindfranklininstitute/RedLionfish ；论文：https://pmc.ncbi.nlm.nih.gov/articles/PMC11413554
- clij2-fft（BSD-3，OpenCL，RL + TV，只有 3D）：https://github.com/clij/clij2-fft ，https://clij.github.io/clij2-fft
- pyclesperanto（BSD-3，OpenCL/CUDA/Metal）：https://github.com/clEsperanto/pyclesperanto
- cuCIM（Apache-2.0，CUDA，`cucim.skimage.restoration.richardson_lucy`）：https://github.com/rapidsai/cucim ；NVIDIA 介绍：https://developer.nvidia.com/blog/cucim-rapid-n-dimensional-image-processing-and-i-o-on-gpus/
- pycudadecon（MIT，只有 CUDA）：https://github.com/tlambert03/pycudadecon ；Janelia cudaDeconv：https://www.janelia.org/open-science/lattice-light-deconvolution-software-cudadeconv
- Dask 博客：在 GPU 上做 RL（只把卷积换成 CuPy，提速有限）：https://blog.dask.org/2020/11/12/deconvolution
- Biggs D. & Andrews M., Acceleration of iterative image restoration algorithms, *Appl Opt* (1997)（RL 约 40 倍）；在 Prato 等的综述里引用：https://arxiv.org/pdf/1210.2258 ；改进版（迭代减少约 79%）：https://dx.doi.org/10.1364/ao.58.003630
- ZEISS SEM Deconvolution（正则化逆滤波 + Lorentzian PSF）：https://knowledge.zeiss.com/rms/en/zen-core/toolkits-modules/visualization-and-analysis-toolkits/sem-deconvolution/process-and-algorithm-of-sem-deconvolution
- Carasso & Vladar，电镜图像的 Linnik PSF 盲去卷积（NIST）：https://arxiv.org/abs/2502.19420v1 ，https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2324.pdf
- BaSiC 平场（Peng et al., *Nat Commun* 2017）：https://www.doi.org/10.1038/NCOMMS14836 （出自 `docs/plan_0.9_cloud_gpu_and_fluorescence.md`）
- Dey N. et al., Richardson–Lucy algorithm with total variation regularization for 3D confocal microscope deconvolution, *Microsc Res Tech* 69 (2006)（RL-TV 原始文献；凭记忆引用，本次没有重新检索）
