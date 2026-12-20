# Vexel Scientific Image Analysis Platform

智能体原生（Agent-Native）的显微与工业科学图像分析平台：**AI 负责规划与少样本学习，确定性算子负责计量，每个结果可复核、可追溯、可复现**。

> **仓库主线说明（2026-12）**：
> - **当前活跃主线**：子目录 [`/vexel/`](./vexel)（Python 3.12 核心科学引擎 + PySide6 桌面端 + CLI + FastAPI 服务，当前版本 `0.8.0b3`，三平台 CI 由 [.github/workflows/ci.yml](./.github/workflows/ci.yml) 持续验证）。
> - **冻结归档原型**：本仓库根目录（React 19 + TypeScript + Express Web Workbench）目前处于冻结维护状态，不再纳入主发布 CI；日常开发、测试与打包请以 `/vexel/` 为准。

---

## 核心能力一览

1. **QuPath / Napari 风格 5 步科学工作台**
   - **01 导入**：单页/多页 TIFF、OME-TIFF、DM3/DM4 与常规图像导入；默认半自动稳妥模式（不自动裁边、不自动触发分割）。
   - **02 预处理与标定**：双端亚像素磁性吸附比例尺标定（悬停锁定起点、拖动双端锁定、`Alt` 自由手绘）、标定后比例尺恒定锚定右下角、可逆信息栏裁剪、4 项核心预处理算子实时预览（未进入分割步骤时不触发下游分割与边界叠加）。
   - **03 手动测量**：标尺测距、灰度剖面/层厚、SAM 滚轮灵敏度点选测量与手工画笔（自动隐藏分割边界，保持画布洁净）。
   - **04 分割与人机协同深度学习升级**：
     - **6 大场景分类配方选择器**（颗粒、多层/纤维、芯片/PCB、细胞/液滴、通用/手工、我的配方），配语义图标与简短命名；默认隐藏底层参数，开启「专家模式」按需展开。
     - **Phase 1 浏览器离线精修**：多 ROI 增量纠错（自动导入已有轮廓 + 橡皮擦删误检 + SAM/闭合自动填充画笔补边界）→ ROI 裁剪 3 类边界感知（内部/背景/边界）少样本残差 MLP 训练，并直接升级或另存配方。
     - **Phase 2 Python 本地/远端 U-Net + LoRA 深度引擎（`vexel.dl`）**：连接 `vexel serve` 后支持 `UNetXS` / `ResNet18-UNet` / `ConvNeXt-Tiny-UNet` + LoRA 微调，自动导出 opset 17 `.onnx` 回传浏览器离线瓦片推理，并附带远端 GPU 基准评测 CLI（`python -m vexel.dl.benchmark`）。
   - **05 报告与复核**：目标表双向联动、低置信复核、D3 直方图/泊松拟合/剖面图、Excel / CSV / SVG / HTML / `.vexflow.json` 导出与 SHA-256 溯源摘要。

2. **批量处理中心（BatchCenter）**
   - D3 实时分段进度条（直观呈现成功 / 失败 / 进行中 / 待处理占比），支持执行中随时暂停、继续与中止，及批量汇总 Excel 导出。

3. **WebGL2 真实 3D 体实验室（Z-Stack）**
   - 基于 Three.js + WebGL2 `Data3DTexture` 的光线步进（MIP / Alpha 合成 / 等值面）与 XY / XZ / YZ 三平面正交切片；
   - Web Worker 三维体计量：26 邻域三维连通域、封闭空腔填充、嵌套三维细胞核识别、Crofton 表面积、PCA 主轴与 **3D N/C 体积核质比**。

4. **域边界与防滥用安全网关 + 统一桌面壳**
   - `Ctrl+K` 折叠式 AI 规划浮层：滑动窗口限流 + 提示词注入/越狱拦截 + 算子白名单清洗 + 纯离线合规降级。
   - `vexel gui` 默认启动统一桌面端（`vexel desktop`），旧 Qt 界面已收敛至 `--legacy-qt`。

---

## 快速开始

### 环境要求
- Node.js 20+
- npm 10+
- （可选，启用 Phase 2 Python 深度学习与 SEM 引擎）Python 3.11+ + PyTorch

### 安装与启动

```bash
# 1. 安装依赖
npm install

# 2. 复制环境变量模板（按需填入后端 API Key；无 Key 时自动离线降级）
cp .env.example .env

# 3. 启动全栈开发服务器（Express API + Vite 前端，端口 3000）
npm run dev
```

访问 `http://localhost:3000`。

### 构建与测试

```bash
npm run lint     # TypeScript 类型检查 (tsc --noEmit)
npm test         # Vitest 自动化测试套件
npm run build    # Vite 生产打包
npm start        # 生产模式运行 server.ts
```

---

## 产品与开发文档索引

| 文档 | 内容说明 |
| :--- | :--- |
| [docs/PRODUCT_SPEC.md](./docs/PRODUCT_SPEC.md) | **完整产品功能说明书**（5 步工作流、双端标定、预处理隔离、分类配方库、Phase 1/2 深度学习、批处理与 3D 实验室） |
| [CHANGELOG.md](./CHANGELOG.md) | **根目录统一更新日志**（Web 工作台 + Phase 1/2 Python 引擎 + 桌面壳全量变更记录） |
| [DEVELOPMENT.md](./DEVELOPMENT.md) | 系统架构、模块清单、API 契约、2D/3D 资源预算矩阵与安全防滥用机制 |
| [docs/GAP_AUDIT_AND_ROADMAP.md](./docs/GAP_AUDIT_AND_ROADMAP.md) | 现状对比、缺口清单与路线图 |
| [vexel/CHANGELOG.md](./vexel/CHANGELOG.md) | Vexel Python 核心引擎与桌面端更新日志 |

