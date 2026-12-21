# F0：荧光评测集候选公开数据集与许可（P7，2026-12-20）

目的：给荧光模块的分割（经典方法、StarDist、InstanSeg、CellSAM）一个固定的评测集，用 `vexel eval` 同一套指标出表。计划的要求（`plan_next_phase.md` 2.3）：二维细胞核、细胞、多通道三类，每类 ≥ 30 张有真值。

**还没有下载任何数据。** 下载要你同意；下面的大小来自各数据集页面。

许可是 2026-12-20 在各数据集的官方页面上核对的。核对时**没有逐个读页面全文**的，在“备注”里写明。

## 结论

- **细胞核：够用，许可干净。** BBBC039、BBBC038 的荧光部分、S-BIAD634 都是 CC0，真值都是人工画或人工修过的，合计远超 30 张。
- **细胞（核 + 细胞体）：许可干净的只有 BBBC007**（CC0，人工画核和细胞），但张数少，页面没写张数，估计不到 30 张。
- **多通道整细胞：没有找到既可商用又有人工整细胞真值的。** 常用的几套（NeurIPS 2022、TissueNet、Cellpose、BBBC020）都限非商业使用。
- Vexel 是商业产品。用非商业数据集给自己的产品选模型、定门槛，本身就可能算商业使用。所以建议 F0 只用 CC0 / CC BY 的数据，整细胞和多通道的空缺用测试者的真实图补（P8 之前要你决定，见末尾）。

## 建议纳入（CC0）

| 数据集 | 内容 | 真值 | 大小 | 备注 |
| :-- | :-- | :-- | :-- | :-- |
| [BBBC039](https://bbbc.broadinstitute.org/BBBC039) | U2OS 细胞核，Hoechst，单通道；200 个视野，520 × 696，16 位 TIFF | 每个核一个实例（PNG，相邻核用不同颜色，要解码），专家人工标注，约 2.3 万个核；自带训练、验证、测试划分 | 图 77.9 MB + 真值 2.8 MB | 来自 BBBC022 的高内涵筛选 |
| [BBBC038](https://bbbc.broadinstitute.org/BBBC038)（2018 Data Science Bowl） | 人、小鼠、果蝇的细胞核；荧光和组织染色混在一起 | 只有 stage1_train 有每个核的掩膜（PNG）；人工标注 | stage1_train 82.9 MB | 只取荧光图（按 metadata 或颜色筛）；stage1_test、stage2 没有公开真值，不下 |
| [S-BIAD634](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD634)（Kromp 等 2020，原始提交 S-BSST265） | DAPI 核，组织切片、印片、细胞涂片和细胞系；79 张，7813 个核 | 先由模型给出粗轮廓，专家逐个修正（TIFF 掩膜） | 约 76 MB（S-BSST265 的 dataset.zip） | 许可写在 S-BIAD634（CC0）上；S-BSST265 页面没写许可，从 S-BIAD634 下载 |
| [BBBC007](https://bbbc.broadinstitute.org/BBBC007) | 果蝇 Kc167 细胞，宽场；DNA + 肌动蛋白两个通道；约 512 × 512，每张约 80 个细胞 | 核和细胞都是人工画的（每个核对应一个细胞），8 位 TIFF 轮廓 | 图 6.2 MB + 轮廓 0.6 MB | 唯一许可干净、有整细胞真值的；张数页面未写 |

合计下载约 250 MB。

## 不建议纳入（许可限制或真值不合格）

| 数据集 | 许可 | 为什么不用 |
| :-- | :-- | :-- |
| [BBBC006](https://bbbc.broadinstitute.org/BBBC006) | CC0 | 真值是 CellProfiler 自动分割的，不是人工；约 27 GB。可以以后用来测失焦，不做分割真值 |
| [BBBC020](https://bbbc.broadinstitute.org/BBBC020) | CC BY-NC-SA 3.0 | 非商业；25 张巨噬细胞，DAPI + CD11b，核和细胞都有人工轮廓，内容本来很合适 |
| [NeurIPS 2022 细胞分割竞赛](https://zenodo.org/records/10719375) | CC BY-NC-ND | 非商业，且不允许演绎作品 |
| [TissueNet](https://deepcell.readthedocs.io/en/latest/data-gallery/tissuenet.html)（Mesmer） | 修改版 Apache，仅非商业学术使用 | 非商业；下载要 DeepCell 令牌 |
| [Cellpose 数据集](https://www.cellpose.org/dataset) | HHMI Research Content Terms，仅限非商业、教育、研究和个人使用 | 非商业；下载前要接受条款并填机构邮箱 |
| [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/) | 无标准许可：挑战之外的使用要组织者明确许可，商业使用也要许可 | 二维荧光集的真值多是“银标准”（自动结果融合），不是人工；Fluo-N2DH-SIM+ 是模拟图 |

## 未核实

- **Human Protein Atlas**（多通道整细胞，有细胞掩膜的 Kaggle 竞赛数据）：网站的许可页写数据库可按 CC BY 4.0 使用、可以商用。但许可页较长，我们只读到前一部分，也没有核对竞赛那套带掩膜的图像是否适用同一许可。如果要补多通道整细胞，这是最有希望的一套，需要再核对。
  - **12-21 再核对**：许可页确认 CC BY 4.0、可商用，要求署名“Human Protein Atlas”并给出处链接。但许可页没提细胞掩膜；HPA 的细胞掩膜来自它自己的分割模型（HPA-Cell-Segmentation，代码 Apache-2.0，权重未写许可），不是人工真值。Kaggle 竞赛页没能读到，竞赛数据的许可仍未核实。结论：补不了整细胞真值的空缺。结果见 `f0_results.md`。

## 需要你决定

1. 同意下载“建议纳入”的四套（约 250 MB）吗？下载到仓库之外（例如 `~/VexelData/f0/`），不进仓库。
2. 整细胞和多通道：
   - 用测试者的真实图补（要他们同意，并给出他们认可的轮廓）；
   - 或者先核实 HPA 的许可；
   - 或者接受非商业数据只用于内部参考、不写进模型卡和对外材料（不建议，见“结论”）。
3. 门槛：计划里的“默认细胞核模型 AP50 ≥ 0.85”在 BBBC039、BBBC038 荧光部分、S-BIAD634 上分别算，还是合并算？建议分别算，并都写进模型卡，因为组织切片（S-BIAD634）比培养细胞难得多。
