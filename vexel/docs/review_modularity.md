# 模块化、可重复性与可验证性审查（2026-12-21，基于 60fce73）

## 1. 现状一览

代码约 6.6 万行：`ui/` 2.4 万、`packs/` 1.7 万，其余是共享层（engine、train、runtime、agent、server 等）。共有 687 个测试。CI 在三个系统上跑，用 `uv --locked`，单个测试作业 33–47 分钟。

已经做对的地方：
- **模块登记表**：`vexel/modules` 的设计是对的。共享代码按 `"包:属性"` 字符串懒加载各模块，一个模块出错不会拖垮别的模块。
- **溯源**：`engine/provenance` 有完整的记录（输入 SHA-256、软件与依赖版本、结果摘要）；`Recipe.digest()` 给配方做了规范化摘要。
- **SEM 测量记录**：按图像 SHA-256 保存，命令行能载入同一条记录。
- **金标准门槛**：SEM 有 10 道计量门槛，3 秒跑完；荧光有基本的 2D/3D 门槛。
- **另一台机器的三次提交**（ba892ba、b8ac518、60fce73）：统一了配置、形态学计算、审计路径和报告组件，并把 `fluo_window` 拆小，从 2003 行减到 577 行。

## 2. 三个模块对平台约定的完成度

| | 液滴 | SEM | 荧光 |
|---|---|---|---|
| 走配方引擎（批量、热文件夹、统计） | ✓ 7 个算子、4 个配方 | ✓ 16 个算子、8 个配方（审查时误写成 1 个、0 个，已更正） | ✗ |
| 运行记录（输入哈希、版本、设置摘要） | ✓ provenance | ✓ MeasurementSet | 部分：summary.json 里只有路径，没有哈希和版本 |
| 手工修改能复现 | ✓ corrections | ✓ 记录内 | ✗ 修改后的标签图不保存（2D） |
| 命令行按保存的设置重跑 | ✓ `--recipe` | ✓ `--record` | ✗ 只能逐个重输 30 个参数 |
| 金标准门槛 | 有 | ✓ 10 道 | 部分：串扰、活/死、重新测量、auto 顺序都没有 |
| 在登记表里登记了报告、批量指标、复核 | 全部 | 缺复核 | 都缺（`packs/fluo/report.py` 已有，但没登记） |

**结论**：平台层已经按模块设计，但真正完整接入的只有液滴。SEM 和荧光的窗口各走各的运行路径，所以批量、热文件夹、复核、统计、溯源这些共享能力对它们大多不起作用。这是"组件之间关联程度"不够的根本原因。

## 3. 具体问题

### 3.1 分层被打破
- `packs/fluo/report.py` 从 `vexel.ui.fluo_canvas` 导入 `auto_range` 和 `composite`。分析层不该依赖界面层：没装 Qt 的服务器上生成报告就会失败。
- `engine/watch_service.py` 直接导入 `packs.sem.calibrate` 和 `packs.fluo.io`，违反了登记表"共享代码不直接导入模块"的规定。应该在 `Module` 里加 `reader` 字段，由登记表转发。
- 没有任何测试检查这些规则，所以它们会继续被打破。

### 3.2 窗口按文件拆开了，按接口还没拆开
SEM 窗口拆成 9 个 mixin，荧光窗口拆成 4 个，但它们共用同一个 `self`：
- SEM：354 个属性里，234 个在一个文件里设置、在另一个文件里读取；24 个属性在多个文件里被赋值。
- 荧光：108 个属性里有 64 个跨文件共用。
- 79 处用 `hasattr(self, …)` 判断别的 mixin 有没有初始化完（`auto_measure_panel` 一个文件就有 26 处）。

后果：任何一个面板都不能单独测试或复用，测试只能启动整个窗口（最慢的 GUI 测试一个要 63 秒）；改一个文件会悄悄影响另一个。60fce73 的拆分是机械搬移，方法之间缺空行，还新增了 `hasattr` 防护，说明拆完之后的依赖关系还没理清。

### 3.3 同一件事有两套实现
- **撤销**：荧光窗口有 `CommandStack`（`push_undo`/`undo`），轮廓编辑又有自己的一套 `_edit_push`/`undo_edit`，两边互不知道对方。
- **画布**：SEM 的 `ImageView`（1483 行）和荧光的 `FluoView`（460 行）各自实现缩放、平移、填充透明度、按键处理，比例尺也是分开接的。
- **设置/结果格式**：液滴用 Recipe，SEM 用 MeasurementSet，荧光用 Settings.to_dict 加一个 summary.json。三种格式记录的字段不一样。

### 3.4 荧光的可重复性缺口（最急）
- 审计身份用的是**路径字符串**的哈希（`fluo_window._audit_identity`），不是图像内容的哈希。同一张图换个位置就成了另一条审计记录；同一路径换了内容，反而还算同一条。
- 导出的 summary.json 里没有软件版本、图像哈希、串扰矩阵的来源（是哪几张对照图）。
- 2D 手工修改后的标签图没有保存，只留了一条"改过"的审计。别人拿到结果，无法复现这些数字。
- 不能用保存的设置在命令行重跑。

### 3.5 验证手段
- CI 没有覆盖率、没有 lint（连只查未定义名字的 F821 都没有）、没有类型检查。
- 测试只有一个大作业：GUI 测试和纯计算测试混在一起，任何改动都要等 35–47 分钟才知道结果。
- F0 公开数据评测（`scripts/eval_fluo_f0.py`）只在本机跑，没有固定的复跑方式。

## 4. 下一步计划

按依赖顺序排列。每一步都有可检查的完成标准；所有步骤都不改变分析结果，除非特别说明。

### M0 修补（约 1–2 天，风险低）
1. 新建 `packs/fluo/render.py`（纯 numpy），把 `auto_range` 和 `composite` 移过去，`ui/fluo_canvas` 和 `report.py` 都从这里导入。
2. `Module` 加 `reader` 字段；`watch_service` 改为通过登记表取读图函数。在登记表里登记荧光的报告。
3. 荧光审计身份改用图像内容的 SHA-256（`engine.provenance.sha256_file`）。
4. 荧光只保留一套撤销：轮廓编辑接到 `CommandStack` 上。
5. 新增 `tests/test_architecture.py`，用 AST 检查以下规则：
   - `core/engine/ops/packs/train/runtime/report` 不得导入 `ui`、`cli`、`server`；
   - 共享层不得直接导入 `packs.<模块>`（登记表除外）；
   - 模块之间不得互相导入。
   
   现存的 `packs.droplet → packs.fluo`（`droplet/detect.py`）要么改掉，要么写明是例外。
- **完成标准**：架构测试通过；在没有 Qt 的环境里能生成荧光 HTML 报告。

### M1 统一的运行记录（约 3–4 天，可重复性的核心）
1. 在 `engine/provenance` 定义一种 `RunRecord`，三个模块共用。它记录：
   - 输入文件的 SHA-256；
   - 软件和依赖版本；
   - 规范化后的设置和它的摘要；
   - 模型权重的 SHA-256 和许可证；
   - 手工修改（标签图文件或修改列表）；
   - 输出表格的摘要。
2. 荧光：加 `Settings.from_dict`；导出时写出完整的 RunRecord，2D 修改后也保存 `labels.tif`；新增 `vexel fluo run --record <summary.json>`，按记录重跑。
3. SEM：给 MeasurementSet 补上 RunRecord 缺的字段（软件版本、依赖版本），格式向它靠拢。
4. 复现性测试：窗口里运行 → 导出 → 命令行按记录重跑 → 表格摘要完全一致。三个模块各一条。
5. 记录运行设备（CPU/GPU、线程数）。StarDist/InstanSeg 在 GPU 上可能有微小差异：记录里写明容差，不要假装逐位一致。
- **完成标准**：三个模块的复现测试都通过；一份荧光结果交给别人，能在另一台电脑上重跑出相同的数字。

### M2 模块约定（约 1 周）
1. `Module` 增加 `run`（入口）和 `settings_schema`，并补全 `report`、`batch_metrics`、`review`。
2. 荧光注册一个粗粒度算子 `fluo.analyze`，内部调用 `analysis.run`，不拆细。这样荧光就能用批量、热文件夹和分组统计。SEM 补上自动测量的算子和至少一个内置配方。
3. 约定测试：对 `MODULES` 里每个 ready 模块参数化运行，检查读图、运行、报告、记录、复现都存在且能跑通。以后新增模块（比如 TEM）只要通过这组测试就算接入完成。
- **完成标准**：三个模块都能跑 `vexel batch`，`vexel hotfolder` 不再写死模块；约定测试通过。

### M3 界面：从 mixin 到"状态对象 + 控制器"（约 2 周，分步做，先荧光后 SEM）
1. 每个窗口有一个明确的状态对象，比如 `FluoSession`，里面放图像、设置、结果、修改、撤销栈。控制器只通过它和信号交流，不再互相读属性。
2. 先做荧光（共享属性 64 个，较少），再做 SEM（234 个）。每次搬一个控制器，搬完就加一条不用启动整个窗口的单元测试。
3. 抽出共用画布基类 `ImageCanvas`（缩放、平移、比例尺、轮廓填充、按键），`ImageView` 和 `FluoView` 都继承它。
- **完成标准**：跨文件共用的属性数持续下降（每次提交在 CI 里输出这个数）；`hasattr(self` 降到 0；每个控制器都有独立测试。

### M4 验证手段（可与 M1–M3 并行）
1. CI 拆成两个作业：
   - 快速作业：非 GUI 测试、架构测试、`ruff --select F821,F811,F823`，目标 10 分钟内；
   - 完整 GUI 作业：保留三个系统。
2. 覆盖率：在 Ubuntu 上加 `pytest-cov`，先只报告不设门槛。这需要下载 pytest-cov，要你同意。
3. 金标准门槛补到荧光的新功能：串扰矩阵恢复、活/死比例、修改后重新测量、auto 的模型顺序。
4. F0 公开数据评测做成手动触发的 workflow（`workflow_dispatch`），结果和 `docs/f0_results.md` 对比，差异超过阈值就报警。数据要在 CI 里下载约 250 MB，单独确认。
5. 把最慢的 GUI 测试（外观切换 63 秒、主题对比 38 秒）改成测状态而不是逐个控件截屏。

### 顺序与协作
- 顺序：先做 M0；M1 的荧光部分紧随其后，这是目前最大的缺口；M2 在 M1 之后；M4 的第 1、3 条可以马上并行；M3 最后做，它改动最大，也最依赖前面的测试兜底。
- 协作：另一台机器正在改同一块代码（`ui/fluo/`、`ui/shared/`）。开始前先约定好每一步由哪台机器负责，避免两边同时改同一批文件。

## 5. 执行情况（2026-12-21，M0–M4 第一轮）

这一轮按 M0 → M1 → M2 → M4 → M3 的顺序做完了第一轮，都还没有提交。分析结果没有变。唯一的数字变化在荧光 HTML 报告：预览图原先总是灰度的第 1 个通道（`_composite_preview` 漏传了 `visible`），现在按通道颜色合成。

**更正**：表里 SEM 那一行审查时写错了。SEM 早已在配方引擎里登记了 16 个算子和 8 个配方。命令行里 `vexel replay` 已经被流式回放占用，所以下面的新命令都叫 `rerun`。

### M0
- 新增 `packs/fluo/render.py`（纯 numpy），存放合成、轮廓和拼图函数；`ui/fluo_canvas` 从这里转出。
- 登记表新增 `image_report`、`reader`、`quick_metrics`、`replay`、`sample`、`settings_schema` 六个字段。热文件夹改为从登记表取指标函数（`packs/<模块>/watch.py`）。
- 共用读图信息移到 `readers/tiff_info.py`。液滴不再导入荧光包。
- 两个窗口的审计身份都改用图像内容的 SHA-256（`provenance.content_sha256`，按文件大小和修改时间缓存）。
- 荧光的撤销合并成一套：「编辑 → 撤销 / 重做」（Ctrl+Z / Ctrl+Shift+Z）。编辑轮廓时走轮廓的撤销栈，其余时候走窗口的撤销栈。应用轮廓修改之后也能撤销。
- 新增 `tests/test_architecture.py`，检查分层和模块之间的导入。现存例外写在 `KNOWN` 里：`train/*` 和 `agent/models.py` 导入 SEM。还检查登记表里写的函数都真实存在，并验证不装 Qt 也能生成荧光报告。

### M1
- `engine/provenance` 新增统一的运行记录 `vexel.run/1`，三个模块共用。它记录：
  - 输入文件的 SHA-256；
  - 软件和依赖版本、运行设备；
  - 规范化后的设置和它的摘要；
  - 模型；
  - 手工修改；
  - 输出表格的摘要（数字保留 6 位有效数字）。
- 荧光：导出写 `*.summary.json`。手工修改过的结果还保存 `*.labels.tif`（2D 另有 `*.nuclei.tif`）。重跑用 `vexel fluo rerun 记录`。
- SEM：CSV 和 Excel 导出旁边写 `*.run.json`。重跑用 `vexel sem rerun 记录`。
- 液滴：`provenance.json` 补上了记录格式、模块、输入哈希和设置摘要。
- 通用命令 `vexel rerun 记录或运行目录` 会按记录里的模块分派。结果不同时退出码为 1。
- 复现测试 `tests/test_reproducibility.py`（metrology_regression）覆盖以下情况：
  - 荧光带手工修改；
  - 改了设置；
  - 文件挪了位置；
  - 文件内容变了；
  - 命令行先分析再重跑；
  - SEM 导出后重跑。

### M2
- 荧光注册了粗粒度算子 `fluo.analyze`，新增 3 个配方：`fluo_nuclei`、`fluo_cells`、`fluo_positivity`。批量统计新增 `FLUO_METRICS`。
- 引擎新增 `engine/rerun.py`：按运行目录重跑配方，并比较结果摘要。
- 约定测试 `tests/test_module_contract.py` 对每个 ready 模块逐一检查：
  - 登记字段齐全；
  - 示例数据能识别成本模块，也能打开；
  - 内置配方能跑通、写出记录并复现；
  - `vexel rerun` 返回 0。
- `ashman_d` 和 `otsu_1d` 移到 `core/split1d.py`，agent 不再导入液滴包。

### M4
- CI 拆成三个作业：
  - `fast`：在三个系统上运行。Linux 上先做 ruff 检查（F821、F811、F823、F632、F7、E9），然后跑非 GUI 测试和金标准门槛。
  - `gui`：在三个系统上运行。
  - `coverage`：每周和手动触发，结果按包汇总写进作业摘要，由 `scripts/coverage_by_package.py` 生成。
- conftest 按文件自动给 GUI 测试打上 `gui` 标记。目前约有 640 条非 GUI 测试和 200 条 GUI 测试。
- pytest-cov 加进了开发依赖。
- 金标准门槛从 10 道增加到 14 道。新增 4 道：串扰矩阵恢复（误差 0.004）、活/死比例（与真值一致）、同一标签重新测量（差 0）、auto 的模型顺序。
- 新增 F0 公开数据评测工作流 `.github/workflows/f0_eval.yml`，只能手动触发。第一次运行要下载约 250 MB，之后用缓存。`scripts/eval_fluo_f0.py` 新增 `--baseline` 和 `--tolerance` 两个参数，基线文件是 `scripts/f0_baseline.json`。
- 慢 GUI 测试：外观切换那条在本机单独跑 2 秒，整套一起跑要 22.6 秒，CI 上要 63 秒。差别来自前面测试留下的窗口，`theme.apply_live` 会把它们逐个重绘。这次没有改，见下面的剩余工作。
- 本机整套测试（非 GUI 加 GUI）全部通过，用时 726 秒。

### M3（第一轮）
- 荧光窗口的数据状态集中到 `ui/fluo/session.py` 的 `FluoSession`，SEM 的集中到 `ui/sem/state.py` 的 `SemSession`。窗口原来的属性名通过 `ui/shared/session.bind_session` 读写这两个对象，所以各个部件可以一个一个地迁过去。
- 轮廓编辑的逻辑移到 `packs/fluo/edit.OutlineEditor`，不依赖 Qt，有自己的测试（`tests/test_fluo_session.py`）。`CommandStack` 移到 `core/command_stack.py`，`ui.shared` 的旧路径仍然能用。
- 新增共用画布基类 `ui/shared/image_canvas.ImageCanvas`，负责场景、按指针缩放、比例尺和适合窗口，`ImageView` 和 `FluoView` 都继承它。
- 棘轮测试：在多个文件之间共用、又不在会话对象里的窗口属性，荧光现在有 61 个，SEM 有 241 个。测试只允许这两个数下降，以后每次迁移完都要把数字调低。

### 第二轮（2026-12-21）
- **窗口状态迁到会话对象**：
  - 荧光：轮廓编辑器、串扰来源、文件饱和度和显示状态（当前通道、z-stack 层缓存、三维体、正交交叉点）都放进了 `FluoSession`。分析线程归工作流面板自己管，窗口关闭时调用 `_stop_run()`。棘轮从 61 降到 51。剩下的都是窗口建好、交给面板用的控件。
  - SEM：自动测量的选择、缓存和待测区域，标注与训练状态（是/不是点击、画笔、点选轮廓、建议框、SAM、所用模型、训练模式和上次训练），以及打开图像的状态，都放进了 `SemSession`。标定、处理、三维、推荐四类线程各归所属面板。关闭窗口和三维按钮改为调用面板的方法（`_end_processing(60000)`、`_tilt_running()`），不再直接读线程。棘轮从 241 降到 214。剩下的是控件、定时器和三项窗口设置（`_sync`、`_prefs`、`workflow`）。
- **GUI 测试收尾**：conftest 新增一个 fixture，每条测试结束后关闭并删除它留下的窗口。外观、主题和 g21 三条测试从 22.6、15.5、13.1 秒降到 7 秒以内。这个 fixture 还发现了一个真问题：SEM 窗口里有两个延时调用没有绑定窗口，窗口删除后仍会执行，现在都绑定到窗口上了（`QTimer.singleShot(0, self, …)`）。
- **共享层不再直接导入 SEM**：
  - `evaluate`、`unreviewed_ids`、`weight_map` 是通用函数，移到了 `core/instances.py`。`packs.sem.annotate` 仍然转出它们，旧的导入不受影响。
  - 传统方法和配方表改为通过登记表获取（新字段 `classical_labels`、`recipes`，查询函数 `modules.part(模块, 字段)`）。训练集按任务名（`sem_particles` 对应 `sem`）选择模块。
  - 架构测试的例外清单 `KNOWN` 已经清空。登记表里每个字符串字段都要求能解析到真实函数。
- 本机整套测试全部通过，用时 661 秒（第一轮之后是 726 秒）。
- **与另一台机器的协调**：开工前 `git fetch` 过，`origin/main` 没有新提交。这一轮改动了 `ui/fluo/`、`ui/sem/` 和 `ui/shared/`（新增 `session.py`、`image_canvas.py`，`command_stack.py` 改为转出）。另一台机器下次拉取后，如果改到这些文件，需要先合并。

### CI 修正（2026-12-21，1d55b8b 之后）
`1d55b8b` 的 CI 上，快速作业在 macOS 和 Windows 上超过 30 分钟被取消，Linux 跑了 24 分钟。原因有三：
- 命令行上的 `-m "not gui"` 覆盖了 pyproject 里 `addopts` 的 `not benchmark`，每周才跑的回归基准每次推送都在跑；
- 计量回归测试跑了两遍；
- 非 GUI 测试本来就比 GUI 测试重。

现在每条 CI 命令都写明 `not benchmark`；最慢的四个文件（`tests/conftest.py` 的 `SLOW_FILES`）标为 `slow`，单独一个作业，与 `fast`、`gui` 并行。四组测试正好覆盖全部 832 条非基准测试，不重不漏。本机快速组从 606 秒降到 238 秒，慢速组 188 秒。

### 剩余工作
- M3 的控件部分：面板目前用的是窗口建好的控件（荧光 51 个，SEM 约 200 个）。下一步是让每个面板自己建控件，窗口只负责组装。这样棘轮数字才能继续下降。`hasattr(self` 还没动。
- 画布基类目前只放了两边完全相同的部分。填充透明度和按键处理两边的行为不同，还没有合并。
- F0 工作流和覆盖率作业要等推送后在 GitHub 上第一次运行，才能确认下载地址和耗时。
