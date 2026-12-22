# 评估：AI 图像识别与通用自动分割（2026-12-21）

状态：评估，未开工。计划条目见 `plan_next_phase.md` 2.6。

## 0. 结论

- **大模型（Claude、Gemini、GPT）适合“看图并决定怎么做”，不适合逐像素分割或测量。**
  - 它可以选方法、调参数、复核结果。
  - 不能让它直接输出轮廓坐标。
- **“尽量通用的自动识别与分割”可以做，前提是分工：**
  - 现有算法与模型产出多个候选；
  - 程序在没有标准答案时自动挑选；
  - 用户修正少量图片后再训练。
- **做不到的：** 没见过的图片类型零样本、无人工就达到测量精度。目前没有公开方法做到。

## 1. 一张 2D 工业图片的 token 数

| 模型 | 计算方式 | 2048×1536 SEM 图 |
| :-- | :-- | :-- |
| Claude（4.7 及以后，高分辨率档） | 每 28×28 像素 1 个 token；长边最大 2576 px；单张最多 4784 | 约 4,070 |
| Claude 普通档 | 长边先缩到 1568 px；单张最多 1568 | 约 1,560 |
| Gemini 3/4 | 按档位固定：低 280、中 560、高 1120、超高 2240 | 1,120（高） |
| OpenAI gpt-5.x，high | 每 32×32 像素 1 块，最多 2500 块，乘 1.2 | 约 3,000 |

- **输入：** 每张 1k–4k token，费用约一美分。
  - 这是按第三方文章引用的每百万 token 2–5 美元粗算的。
  - 正式使用前要按各家官方价目核对。
- **输出是大头：**
  - 每个颗粒的多边形约 100–150 token，200 个颗粒就是 2–4 万 token。
  - 而且坐标是近似的。
- **只当规划者：**
  - 输入一张低分辨率缩略图加统计数字，输出方法和参数。
  - 一张图合计约 3–5k token。

## 2. 准确度证据

| 方式 | 证据 | 结论 |
| :-- | :-- | :-- |
| 大模型直接定位、计数 | Claude、OpenAI 官方文档都写明：坐标近似；小而多的物体计数近似 | 不能用于测量 |
| 大模型做检测 | RF100-VL：Gemini 2.5 Pro、Qwen2.5-VL 等通用多模态模型不如专用检测器；GroundingDINO 换到陌生领域，mAP 从 49.2 掉到 15.7 | 换领域大幅下降 |
| Gemini 掩膜输出 | 返回 0–1000 归一化框和概率图掩膜；未找到工业或显微图像上的精度数据 | 只能当参考 |
| SAM 3，文字提示 | 36 个显微数据集上，平均 mSA：荧光细胞 SAM 3 0.143，Cellpose-SAM 0.363，µSAM 0.347；细胞核 0.255 对 0.483。病理图上同一个 "cell" 提示，NuInsSeg 68% mIoU，PanNuke 6% | 文字提示不稳定 |
| SAM 3，给准确的框 | 病理图上每个实例一个框：mIoU 81–87%；点提示只有 16–50% | 画轮廓准，难在“分割哪些东西” |
| 本项目 E1 | 冻结 SAM / DINOv2 特征加岭回归 F1 0.3；warm-start 微调 0.88 | 少量标注加微调最有效 |
| 本项目荧光 | 全细胞最好 AP50 0.500（InstanSeg），经典方法 0.147；细胞核 StarDist BBBC039 0.906，组织切片 0.675 | 换数据集掉得多 |

**SAM 3 的部署条件：**
- 8.48 亿参数，官方要求 CUDA GPU，Mac 本地很可能跑不动。
- 许可证是 Meta 自定的 SAM License，没有明确写商用条款；发布前要请人审阅。
- 权重在 Hugging Face 上，需要申请访问。

## 3. 架构

Vexel 已有约 60% 的零件：
- 三个模块的经典流程；
- StarDist、Cellpose、SAM 点选；
- 模块登记表；
- warm-start 微调与 Modal 训练；
- 金标准评分门。

| 层 | 做什么 | 现有零件 |
| :-- | :-- | :-- |
| 1. 判断类型 | 读文件元数据；用 DINOv2 特征做一个小分类器（SEM、荧光核、荧光细胞、液滴、其他）。大模型看 280 token 缩略图作辅助，默认关，不发图 | readers、`modules` 登记表、`agent/models.py` |
| 2. 多个候选 | 对同一张图跑：各模块的经典配方、StarDist、Cellpose-SAM；之后加 SAM 3 或 µSAM 自动提示，用用户点过的样例作示例提示 | 配方、`packs/*/ops.py`、`train/` |
| 3. 自动挑选 | 没有标准答案时打分：几种方法的一致性、轻微扰动下的稳定性、尺寸和圆度分布是否合理、与以往同类图的统计是否一致。可选：大模型看叠加图复核 | `golden_eval`、`core/instances.evaluate` |
| 4. 修正后再训练 | 用户修正 5–20 张后微调，模型进入候选 | 现有标注、训练、启用门 |
| 5. 评测集 | 每类图片有带标注的测试图；计算“自动挑选”与“人工挑最好”的差距 | `vexel eval`、F0 评测 |

## 4. 把握

| 目标 | 把握 | 时间 |
| :-- | :-- | :-- |
| 把第 3 节框架做进 Vexel | 高，约 85% | 4–6 周 |
| 已覆盖类型（干净背景 SEM 颗粒、细胞核、液滴）自动结果不改就能用 | 中高，约 70% | 同上 |
| 修正 5–20 张后，新类型达到可用 | 约 70–80% | 每类 1–2 天 |
| 没见过的类型零样本达到测量精度 | 低，20–30% | 不作为目标 |
| 大模型直接分割 | 不建议 | — |

**风险：**
1. **真实标注不够，这是最大瓶颈。** 没有评测集，第 3 层的挑选无法验证。
2. **SAM 3 需要 CUDA GPU。** 放到云端跑涉及客户图片上云，需要客户同意。
3. **SAM 3 许可证需要审阅。**
4. **发图给大模型必须保持默认关闭**，由用户主动开启。

## 5. 来源

- Claude vision 文档：https://platform.claude.com/docs/en/build-with-claude/vision
- Gemini media resolution：https://aistudio.google.com/docs/media-resolution
- Gemini image understanding：https://aistudio.google.com/docs/image-understanding
- OpenAI images and vision：https://developers.openai.com/api/docs/guides/images-vision
- Roboflow100-VL（arXiv 2505.20612）：https://arxiv.org/abs/2505.20612
- Archit & Pape，Revisiting foundation models for cell instance segmentation（MIDL 2026，arXiv 2603.17845）：https://arxiv.org/abs/2603.17845
- Is SAM3 ready for pathology segmentation?（arXiv 2604.18225 v3，2026-05）：https://arxiv.org/html/2604.18225
- SAM 3 代码与许可证：https://github.com/facebookresearch/sam3
- 本项目：`plan_dl_platform.md` 6.6（E1）、`f0_results.md`（荧光 F0 实测）
