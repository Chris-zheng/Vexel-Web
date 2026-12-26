# 更新记录

## Unreleased

- Fixed a random crash after a window had been closed: Python could clean up the closed window's leftovers inside a background calculation, where Qt does not allow it. The cleaning now happens on the interface thread only (`ui/shared/garbage.py`; found through a segmentation fault on Linux CI).
- The program no longer crashes when a window is closed, or another image is opened, while background work is still running: text recognition or a preview in SEM, candidates, training, a fluorescence analysis or 比较方法 that takes longer than a few seconds. Every background thread is now kept until it ends, also one that starts after its window closed (a delayed 预处理 preview; seen on macOS CI), and a result nobody waits for is dropped (`ui/shared/threads.py`); opening another image no longer waits for the first one's text recognition.
- Models you train are yours, and the standard ones stay as shipped. A trained model is saved under an id of its own (`user-…`), is never switched in by itself (**设为我的模型** does it) and never becomes anyone's default. The standard models are pinned by version and SHA-256 (`runtime/defaults.py`); importing, training or removing cannot replace one, and every training starts from the standard model unless another is chosen. Before, trained models were saved under the standard id and the last by name became the default. `vexel trainset train --enable` replaces `--no-enable`. **存为方案** offers an unused name and asks before it replaces a saved method.
- Retraining is better: training regions are scaled by the grey levels of the whole image, as the model scales it when used, not by the regions' own (+0.05 F1). On 32 real SEM images, outlining two small regions and retraining took F1 on the rest of the image from 0.69 to 0.84 (hand outlines) and 0.87 (Segment Anything, corrected); one image in six got slightly worse (docs/eval_retraining.md, `scripts/eval_retrain.py`).
- Default methods checked against known answers (docs/audit_default_methods.md, `scripts/audit_sem_methods.py`):
  - 荧光 whole cells: each stained pixel goes to the nearest nucleus. The border used to be put where the stain is dimmest, which is wrong for actin and membrane stains (BBBC007 F1 0.26 → 0.69). Without a nuclear stain the result says that touching cells are often not separated.
  - SEM bright particles: the grey threshold is recommended, no longer 叠压晶体, which scored 0.14 lower on the 123 real images it was recommended for.
  - 截面层厚: scan stripes are no longer reported as layers. 弯曲层: the preset no longer creates false interfaces.
  - 球形颗粒: found on noisy images too; its sensitivity is no longer changed automatically. 细胞与核: the nucleus outline is no longer too large (area ratio +22 % → under 1 %).
  - 线宽与间距: lines with bright edges are measured between the edge peaks (width −69 % → −6 %, right line count), and the result says that this is slightly narrow.
- SEM 颗粒与缺陷: **候选**. A click on the 颗粒 tile segments the image with every particle method in the background (灰度阈值, 叠压晶体 and 环形 in both polarities, 球形颗粒, the particle model; each adjusted to the image), ranks them by how much the others agree with them, and uses the first; a row of up to four thumbnails under 方法 (the image with each one's outlines, the first tagged 推荐) switches to another with one click. Nearly identical results are shown once. Nothing is measured until 运行; a method asked for by name, settings changed while comparing, and results already run are never replaced. 视图 → 比较全部颗粒方法 turns it off. On 99 EMPS images the method it picks scores mean F1 0.59 against the hand outlines, against 0.44 for the appearance recommendation (0.73 on images with more than 5 particles), and on 153 expert-checked SEM images (NFFA) 0.66 against 0.50; 5–9 s an image here (`core/consensus.py`, `packs/sem/consensus.py`, `ui/sem/consensus_panel.py`; `vexel sem benchmark --consensus`; docs/plan_segmentation_quality.md S1).
- SEM 灰度阈值 (颗粒) now takes its smallest particle size from the typical particle size of the image, as 亮边屏障 and 环形 already did (EMPS: 颗粒·暗 F1 0.30 → 0.38 when chosen from the window).
- SEM training regions: automatic objects smaller than 最小直径 are no longer trained on as particles. They were never shown or measured, so they could not be deleted, yet a region marked complete counted them; pieces cut by the region's edge still count (`annotate.particle_review`).
- 荧光细胞 ③ 分析: **比较方法** under 分割模型 segments the image with the classical route and every installed model that can work on the chosen channels (StarDist and InstanSeg only with a nucleus channel), with the workflow's settings, and shows them as thumbnails ranked by agreement, the first tagged 推荐; a click sets 分割模型 (运行 measures). Cells grown from the nuclei by the same classical step count as one opinion; with fewer than three opinions the usual preference order stands (`ui/fluo/compare_panel.py`, `packs/fluo/consensus.py`; `scripts/eval_fluo_f0.py --method consensus`).

- 荧光细胞 ④ 结果: a cell on the picture and its row in the per-cell table pick each other, as SEM particles already did. A row outlines its cell with a yellow glow that keeps its width at any zoom, dims the other outlines and brings the cell into view; a click on a cell picks and scrolls to its row, and a click on the background drops the pick. A 3D result uses the projection shown. In a time-lapse, a row also picks the cell's track and lineage. The editing tools keep their own clicks (`ui/fluo/cell_pick.py`; the picked-cell highlight of 合并 and of tracks is drawn the same way).
- 荧光细胞 ② 反卷积: a fourth method, **稀疏反卷积** (sparse deconvolution, Zhao et al. 2022): a sparse-Hessian reconstruction, then Richardson–Lucy (`ops/prep/sparse.py`). It has 保真度 (0 = from the image's noise) and 稀疏度 (0.02) in the form, with Hessian iterations and z 连续性 in records. On synthetic filaments it is never worse than RL 30, and the error is 5–12 % lower from 50 to 2000 photons. It adds 0.75 s for 1024² and 34 s for a 40×1024² stack (docs/eval_sparse_deconvolution.md, scripts/eval_sparse_decon.py). Not yet tried on real images.
- Richardson–Lucy no longer diverges on images with large exact-zero regions (sparse results, offset-subtracted images clipped at 0). The blurred estimate is kept above a floor and the estimate ≥ 0; before, FFT rounding sent it to ±inf by 60 iterations.
- 荧光细胞: **像素** and, for a z-stack, **z 间距** under the image line of ② 预处理, filled in from the file (未知 when it has none). Before, a file without a calibration could not get one: the theoretical PSF of 反卷积 asked for a pixel size "in the image information", which had no field. A typed value applies to the preview, the scale bar, every time point and scene of that file and the analysis record (`read_info` now keeps `z_step` too; `io.read(z_step=)`), and removes results measured with the old value; another file starts again from its own (`ui/fluo/calibration.py`).
- SEM workflows: 15 tiles became 10, one per kind of measurement. 颗粒与缺陷, 截面层厚 and 嵌套区域 each show **方法** under the tiles (颗粒: 灰度阈值 · 亮边屏障 · 环形 · 球形匹配; 截面层厚: 标准 · 弯曲、弱对比; 嵌套区域: 膜线围成 · 大细胞与核); each method keeps its own settings and preprocessing, and the 工作流 line names it. A click on 颗粒与缺陷 picks the method the particles' appearance points to (the 推荐 tag, now on the 颗粒 tile), otherwise 灰度阈值; 球形匹配 is never picked automatically (it fails on dispersed particles and is only slightly better than 环形 on dense ones, docs/sem_segmentation_review.md). Records, batch recipes and suggestions naming 环形颗粒, 叠压晶体 and the like open as before (`analysis.tile_of`, `tiles`, `variants`; `Preset.tile`, `Preset.variant`).
- Windows: a step page in 液滴 and 荧光细胞 is always exactly as wide as the panel (`side_panel._FitWidth`); a row too wide for Windows' fonts squeezed instead of pushing every label past the right edge (CI, `test_step_panel_meets_the_image_and_keeps_everything_inside`); the layout test names such rows in the warnings summary.
- One 运行 in every module: on ③ the bottom-right button no longer turns into 运行 › / 运行分析 ›; it is always 下一步 ›, greyed out with “先点‘运行’” until a run has finished. 运行 in the panel (Ctrl+Enter) is the only run.
- A line under 运行 says how the last run went: ⏳ running, ✓ done with what it found and the time (so a run that finds the same as before still shows it ran), ✗ failed with the reason (the whole error on hover), ■ stopped, or ! not started and why. Fluorescence failures used to show only under ④ 结果 and in the status bar.
- Interface texts without explanations in brackets: drop-down options show the short name with the explanation on hover (`widgets.add_choice`), and menus, buttons and status lines lost their “（…）” notes (批量分析…, 模型…, 专家模式, 并排对比…, 跟踪所有时间点 …); statuses use “ · ” (信息栏 · 待确认, 2 nm/像素 · 仪器元数据 · 已确认). Units, abbreviations and the names of measured quantities keep theirs (半径（像素）, 二次电子像（SE）, 等效圆直径（平均）).
**For testers** (all in SEM, 荧光细胞 and 液滴 alike)
- 叠加层 on the image, top right: an eye to show or hide what is drawn over the picture (the same switch as 标注 in the toolbar, H) and a slider for how opaque it is (10–100 %). In SEM it is the same opacity as Shift+wheel and the 图层 panel.
- The segmentation stays on the picture after ③ 分析. SEM: a live preview no longer disappears when you open ④ 结果 or another step (it is not computed again there, and 运行, another method, another image or 标注与训练 still take it away). 液滴: after a run the frames with their outlines stay in the image area; the cards and charts are one click away (图表).
- Choosing another workflow takes the old segmentation off the picture. 液滴 now does this too (SEM and 荧光 already asked before removing results); a saved run stays where it is and 文件 → 载入记录… shows it again.
- Opening an image processed before asks 「载入上次分析结果」 or 「从头开始」, with the same box and words in every module. 荧光细胞 now also offers a result that was never exported (each analysis is kept under `~/.vexel/fluo/last/`), so an image analysed only part of the way is offered too.
- The right-hand step panel: one border where it meets the image (SEM had a strip of window between them, and the border only ran beside the open page). Step names, page text, inputs and buttons start at the same distance from the edge (headings, ① 导入 and the warning badges were 2–4 px off), and nothing runs past the right edge: the workflow tiles use fewer columns and the export buttons wrap when names are long (English).
- The left 图层 panel: each layer's eye is a small button with an eye icon (crossed out while hidden) instead of a bare ◉/○, Auto and Full look like buttons, layer rows have a visible border, and the panel meets the image in one 1 px line.
- 液滴: H (标注) hides and shows the droplet outlines again (it only changed the layer's eye).
- 荧光细胞 ② 预处理 is now a row of buttons, as in SEM: 平场校正 · 均一化/去背景 · 降噪 · 反卷积 · 通道配准 (deconvolution is one of the buttons, not a section of its own). A click turns a step on and shows only its few settings under the buttons; a click on another step that is on shows its settings; a click on the step shown turns it off. While ② is open the picture shows the effect: the corrected image of what is shown (projection or plane, in 2D), computed in the background. 均一化/去背景 is the background subtraction the workflows always did (on, radius 自动 = from the nucleus size, as before); its radius moved here from 专家模式's 背景半径, and it can now be switched off.
- 卷帘 (before / after curtain) in 荧光细胞 too: the same toolbar button and yellow line as SEM (Shift+B); left of the line the picture before preprocessing.
- SEM ② 预处理: a click on a one-click button now also shows that step's few settings under the buttons (反卷积: method, σ, iterations; the rest stay in 专家模式), editable there. In both modules the step buttons take fewer columns when their names are long (English), so ② never runs past the panel.
- Choice lists name the method only: 「效果好」「适合产线」「较慢」「拖尾长」「按物镜参数」 moved into the tooltips. A setting that applies to one method only (iterations for Richardson–Lucy, the polynomial order, the Gaussian or rolling-ball scale) is shown only with that method; 0 that means automatic reads 自动.
- 荧光细胞 time series: the 时间帧 T slider keeps the workflow, the channels' display ranges and the preprocessing when it moves (it used to start the image over); ▶ plays the time points in a loop. A result belongs to its frame and is removed when the frame changes. Tracking cells over time: see the next entry.
- 荧光细胞 cells over time (2D): ③ 分析 → 所有时间点（跟踪细胞） runs the workflow on every time point with the same settings and links the cells frame to frame (分裂 on: a dividing cell's two daughters start new tracks under their mother; 停止 keeps the frames done). Moving T shows each frame's cells coloured by track, with the track number and a short trail; ④ 结果 adds the number of tracks, divisions and lineages, a table of cells, divisions, cells appearing and gone per time point, and the lineage tree (a click goes to that frame). 导出表格 writes every frame's cells with `track_id`, `parent_id`, `lineage_id`, plus `_tracks.csv` and `_counts.csv`. - 荧光细胞 intensity over time: with tracks, 图表 shows any per-cell quantity (each channel's intensity, area …) of every track against the time point, or relative to its first frame (F/F₀). Click a cell in the image, a row under 谱系 or a line in the chart to pick out that cell's lineage: its tracks bold, a dashed line from the mother to each daughter. ④ 结果 has 强度随时间 › to open it. 导出表格 also writes each channel's mean intensity as a table of time points × tracks (`…_<channel>_mean_over_time.csv`). Not yet: z-stacks over time.
- 荧光细胞 correcting links: ④ 结果 → 修改连接 has 断开 (from the cell clicked on, a new track; on a daughter's first frame, cut from her mother), 接上 (two tracks are one cell: click one, then the other in another frame) and 标为分裂 (click the mother the frame before, then the daughter; a mother that went on is cut there). Ctrl+Z undoes and Ctrl+Shift+Z redoes; a change that cannot be made says why. The corrections are kept, in order, in the exported record.
- 荧光细胞 large images (docs/eval_large_image_loading.md): a z-stack or time point is read about twice as fast with half the memory (a 1.3 GB stack: 0.3 → 0.1 s, 2.7 → 1.4 GB); a stack too big to keep (over 3 GB) is projected a few planes at a time (4.2 GB: peak 8.6 → 0.5 GB). 三维投影 appears in under a second (5.5 s for a 1.3 GB stack). Dragging the Z or T slider shows the plane or time point where the handle rests instead of working through every one passed; ▶ reads the next time point while the current one is shown; the time points kept in memory are limited to 2 GB (they were 16 whatever their size). A file of 256 MB or more is shown before its fingerprint is worked out (it is read in the background); 载入上次分析结果 is asked a moment later, if the image is still open without a result (a 5 GB time series: picture after 0.7 s instead of 2.5 s). Very large 2D images (above 40 megapixels, e.g. a 32k × 32k slide) are shown at screen resolution like SEM's big images: a 1 GB slide opens in 2 s instead of about a minute (peak memory 44 → 11 GB), zooming and panning take a few milliseconds, and outlines, the 卷帘, the side-by-side view and the layer eye and opacity work at every zoom; 导出当前显示的图 of such an image is at most 8192 pixels a side. Results do not change.

**Development**
- Shared between SEM and 荧光: `ui/shared/prep_panel.py` (`PrepPanel`: step buttons + the clicked step's short `PrepForm`; `ui/quick_prep.QuickPrepStrip` is now this class), `ui/shared/compare.py` (`CompareCurtain` on any `ImageCanvas`, used by `sem_canvas.ImageView` and `FluoView`; `compare_action` for the toolbar's 卷帘). Catalog: `Param.advanced` / `when` / `zero`, `Op.switch` and `Op.is_on`, `Op.visible(values, compact=)`; new fluorescence entries `fluo_background` (`Settings.background_method` / `background_radius`; 0 there = off, None = 自动 as before), `fluo_flat`, `fluo_register`. `PrepForm.show(..., compact=True)` hides advanced settings, applies `when` and leaves out a switch's off value. Fluorescence: `ui/fluo/prep_panel.py` rewritten on `PrepPanel` (preview on a `QThread`, `wait_prep_preview` for tests), `FluoView.set_composite(rgb, before)`, `show_timepoint` and the ▶ timer in `ui/fluo/zstack_controller.py`; the expert-box `bg_spin` is gone. Gap list and what stays separate: measurement tools (SEM's manual-measurement items vs fluorescence's single length line) are not merged yet. Tests: `tests/test_shared_prep_compare.py`, new cases in `tests/test_fluo_gui.py` and `tests/test_prep_catalog.py`.
- `ui/shared/overlay_control.py` (`OverlayControl`), wired by `ShellMixin._shell_overlay_control(view, act, set_opacity)`; `FluoView.set_overlay_opacity`, `FrameView.set_overlay_opacity`. `ui/shared/side_panel.py` (`side_panel`, `page_scroll`, `page_layout`, `INSET`) for the step panel of every module; `RecipeTiles` reflows its columns, `pages.FlowRow` wraps a row of buttons. Theme: `QFrame#sidePanel`, `QMainWindow::separator`, layer panel buttons, `qproperty-indent: 0` on labels with padding. SEM: `pause_live_preview`; 液滴: `_reset_results_if_changed`; 荧光: `_keep_last_result`. Tests: `tests/test_overlay_and_layout.py`.
- `SpatialVolume.read_timepoint(t, z=None)`: a time point (or some of its planes) as one ndarray; readers may register a fast path (`_fast_read`), `TiffReader` does (tifffile page reads; its `TiffFile` stays open until `close()`). `packs.fluo.io.read` uses it, and `_stream_projection` above `STACK_LIMIT`. `packs.fluo.volume.prepare` bins whole pixel blocks per chunk of planes. `ui/fluo/zstack_controller`: `T_CACHE_BYTES`, `_keep_timepoint`, `_read_ahead`, `T_DRAG_MS` and `_z_drag`. `engine.provenance.content_sha256_async` (daemon thread, shared with `content_sha256`); `ui/fluo/opening.FluoOpenMixin` (`DIGEST_AHEAD_BYTES`, audit entries queued until the digest is known, `_when_digested`). Huge 2D planes: `ui/shared/pyramid_canvas` gains `PyramidImageSource.from_planes` (strided views, `channels=True`), `MappedSource` (derived tiles with a halo), `rgb_to_pixmap`, and controller `render` / `origin` / `parent` / `set_scene_rect` / `set_render`; `CompareCurtain.set_before_tiles` / `sync` / `draw_all`; `FluoView.set_tiled` / `wants_tiles` / `sync_tiles` / `saved_note`, `TILED_PIXELS`, `EXPORT_MAX_SIDE`, `label_colours` + `labels_rgba` (`mask_overlay_rgba` unchanged in output); selection drawn as its bounding box; `packs.fluo.render.montage_corners`; `channel_panel._show_tiled` / `_colour`; `prep_panel._prep_source`. Tests: `tests/test_large_images.py`, `tests/test_fluo_tiled_view.py`.

## 0.8.0b7 — seventh 0.8 tester build (2026-12-24)

The first build meant to be installed from the desktop installers ([install guide](docs/closed_testing/install.md)).

**For testers**
- Windows: an opened TIFF (image, flat-field image, PSF file) is no longer kept open, so it can be moved, renamed or deleted while Vexel runs (in 0.8.0b6 it stayed locked until Python's garbage collection).
- Tester guides: installing from the DMG / setup.exe comes first (unsigned-build prompts, the command-line tool, installing the InstanSeg / StarDist models, upgrading); uv stays for Intel Macs, Linux and local training. Known issues brought up to date. A workflow-suggestion image collection sheet (`docs/closed_testing/workflow_suggestion_images.md`).
- 荧光细胞 ③ 分析 → ✦ 用文字描述 now suggests workflows without a sentence. One line shows what the file settles (channels and their roles, z-stack, pixel size, optics). Below it are up to 3 workflows the channels can run, each with reasons you can check (for example "有 Calcein 和 PI 两个通道"). Clicking one fills in its settings without running it. When the rules cannot tell, one multiple-choice question is asked. Workflows the image cannot run are listed with what is missing (no live/dead dyes, fewer than two markers …) and their icons still work. With channels named only C1/C2, the roles are marked as guesses. With 分析用 → 三维, spots, colocalisation and live/dead are listed as not available in 3D (the default, the maximum projection, runs all of them). A sentence still decides; when it asks for something the channels cannot do, that is said.
- Each suggestion and the workflow finally chosen are logged on this computer (`~/.vexel/suggestions.jsonl`: channel names and count, z planes, suggestions and reasons, the choice and whether a question was asked; no images, no file paths), to measure how often the suggestions are right. Off in 偏好设置 → 工作流 → 建议记录.
- SEM and 液滴 do the same. SEM ③ 分析 → ① 工作流 → ✦ 用文字描述 shows, without a sentence, up to 3 workflows from the offline recognition behind the 推荐 tag (no extra wait), each with the evidence it found (for example "77 个圆形目标……等距排列") and its confidence; the particles' look picks the particle workflow (叠压晶体, 环形颗粒 …). The facts line shows the size, the calibration, the instrument, the detector (SE or BSE), kV and stage tilt when the file has them. Types the evidence speaks against are listed with that evidence. When the recognition says it cannot tell, or two types are close, one question is asked. A click picks the workflow as its icon would; nothing is measured. A sentence is read by the same matching 生成 uses, and when it asks for another type than a clear recognition, that is said.
- 液滴 ③ 分析 → ✦ 用文字描述 looks through the recording once (about a second) and suggests up to 3 of the four recipes, with the numbers behind them (cell spots per droplet, which channel is fluorescence). Fluorescence recipes are listed as unavailable without a fluorescence channel. When the cell spots are borderline, one question is asked. A click fills in the planner's draft for that recipe (channels, flow direction, droplet size range) without running or trying it; 生成 with a sentence still drafts and tries a plan on the first frames, as before. Both modules log to the same file, under the same switch.

**Development**
- `SpatialVolume.close()` releases the file a reader opened (the TIFF reader registers its zarr store); `packs.fluo.io.read` closes it once the pixels are loaded.
- `vexel.packs.fluo.suggest` (Qt-free rule layer: `suggest`, `channel_roles`, `facts`; reuses `goal.workflow_from_words` and the dye patterns in `analysis`), `vexel.core.suggestion_log` (shared by all modules: `append`, `read`, `enabled`), `ui/fluo/suggest_panel.py`. Design: `docs/eval_ai_workflow_suggestion.md` section 4. The scores are estimated priors, to be replaced with counts from the log.
- Suggestions for SEM and 液滴: `vexel.packs.sem.suggest` (`suggest`, `from_plan`, `facts`, `image_type`, `log_record`; from `recognize.probe` scores and evidence, `appearance.recommendation` via the plan, and `plan.GOALS` / `goal_recipe` for a sentence) and `vexel.packs.droplet.suggest` (`suggest`, `draft_for`, `log_record`; from `agent.probe` and `planner.Goal.parse` / `planner.draft`). Shared pieces: `vexel.core.suggestions` (the `Suggestions` dataclasses, moved out of the fluorescence pack), `core.suggestion_log.Tracker` (logs a suggestion with the choice that follows, and later switches), `ui/suggest_card.py` (`SuggestionCard`, moved from `ui/fluo/suggest_panel.py`, which re-exports it); windows: `ui/sem/suggest_panel.py`, `ui/droplet/suggest.py`. The SEM 推荐 tooltip now translates each reason on its own. Thresholds are estimates until the log has counts.
- Preprocessing (P4): the background, denoise and deconvolve settings come from a shared catalog, `vexel.ops.prep.catalog` (`Param`, `Op` with `modules` / `dims` / `bind`, `CATALOG`, `ops_for`, `params_model`); `packs.sem.process` re-exports them and keeps `OPS`. The SEM 图像增强 form is built by the shared `ui/prep_form.py` (`PrepForm`), ready for 荧光 and 液滴 to use. `QuickPrepStrip(ops, parent)` takes each module's quick steps (SEM: `ui.sem.common.SEM_QUICK_PREP_OPS`). Nothing changes in how it looks or what it computes (before/after screenshots of the panel are identical).
- Preprocessing (P4, fluorescence): 荧光细胞 ② 预处理 → 校正与复原 takes its denoising and deconvolution inputs (method, strength, iterations, PSF source) from the shared catalog (`fluo_denoise`, `fluo_deconvolve`, named by their `Settings` keys) and builds them with `PrepForm` (new `inputs` / `set_values` for pages that lay inputs out themselves). The flat field, registration channel, PSF file, bead image, objective and the measurement switch keep their own controls; see `docs/eval_preprocessing_decon.md` §6c. The page looks the same, and settings and records keep the same keys (before/after screenshots identical).

## 0.8.0b6 — sixth 0.8 tester build (2026-12-23)

Everything listed under the UI5–UI9 entries below, plus preprocessing and deconvolution.

**For testers**
- 荧光细胞 ② 预处理 has a new group, 校正与复原:
  - 平场校正 (choose a flat-field image) and 通道配准 (align the channels to a reference channel). When the flat-field image does not fit a newly opened image, it is switched off and the reason is shown next to it.
  - 降噪: Gaussian, median or non-local means, before segmentation.
  - 反卷积: Richardson–Lucy or Wiener, 2D or on the whole z-stack before the projection. The PSF can be:
    - theoretical, from the objective (NA, immersion, widefield / confocal / two-photon). These are read from OME-TIFF, CZI, ND2 and LIF; values that were not in the file are marked as assumed. Wavelengths come from the metadata, a dye in the channel name (DAPI, Alexa Fluor 568, Cy5, mCherry …) or the laser line;
    - measured, with 从珠子图生成… (isolated, unsaturated beads averaged; a multi-colour bead image gives one PSF per channel);
    - a PSF file (its voxel size is read and the PSF resampled to the image's).
  - Segmentation uses the restored image; intensities are measured on the corrected original unless 测量也用降噪/反卷积后的图像（高级） is ticked. The run's log says which.
- `vexel fluo rerun` finds a moved flat-field image or PSF file next to the record, or takes its new place with `--flat` / `--psf`.
- SEM ② 预处理 → 反卷积（去束斑模糊）: method Richardson–Lucy or Wiener (one pass, suited to production recipes), beam blur Gaussian or Lorentzian (long tails). Richardson–Lucy now runs about five times faster (1024² image: 457 → 94 ms) with mirrored edges; records made before keep the old computation and replay with the same numbers.
- SEM batch: the window's steps before segmentation are now carried into the batch recipe (they were dropped, so batch numbers could differ from the window's). The batch table has a `prep_noise_ratio.max` column: how much the preprocessing amplified pixel noise.

**Development**
- `vexel.ops.prep` (noise, background, flatfield, psf, decon) is the preprocessing shared by SEM, 荧光 and the recipe operators; 60 golden cases recorded before the move are pixel-identical (`tests/golden/prep_golden_v1.json`). `decon.richardson_lucy` (FFT, 2D/3D, optional TV, edge modes, padding per axis) and `decon.wiener`; `psf.widefield_psf`, `confocal_psf`, `twophoton_psf`, `bead_psf`.
- `vexel.packs.fluo.restore`: `restore`, `channel_psf`, `fit_psf`, `load_psf(path, channel)`, `save_psf` (one PSF or one per channel), `psf_from_beads(_all)`, `dye_wavelengths`. `analysis.prepared`; `Result.meas_base` (remeasure reuses it). `record.replay(flat=, psf=)`.
- `vexel.ui.selfcheck --smoke` also runs every denoising, background and deconvolution path once, so a build missing a compiled scikit-image or SciPy module fails at build time.
- Evaluation and plan: `docs/eval_preprocessing_decon.md`.

### Earlier unreleased changes (UI5–UI9), also in 0.8.0b6

**For testers**
- 标注与训练 is the same page in all three windows (UI5). ③ 分析 starts with 分析 | 标注与训练; the page has ‹ 返回分析, then ① what is annotated, ② 标注 (the tools as a grid, three a row) and ③ 训练 (one primary button).
  - SEM: the same tools as before, in the shared layout; the sub-page that was 分割 is called 分析.
  - 液滴: brush training happens in the window, no separate window. 液滴画笔 · 背景画笔 · 橡皮 paint on the frame in the image area (the 帧 slider moves to another frame), the preview is drawn over it, and 用于分析 saves the training file and chooses 画笔训练. Choosing 画笔训练 or clicking 训练… opens the page. `vexel brush` opens the droplet window on this page.
  - 荧光细胞: 删除 · 合并 · 切开 · 添加 moved from ④ 结果 to this page (④ 结果 keeps a 修改轮廓… link; the toolbar's 改轮廓 also opens it). Changes not yet applied wait when you go back to 分析. ③ 训练 is greyed: training fluorescence models is not there yet.
- 文件 → 最近打开 in all three windows: the last ten files of that module (示例数据 is not kept), with 清除列表.
- The three windows look the same in more places (UI6):
  - the toolbar ends 适应窗口 · 标注 (H) and then the module's own view switch (SEM 卷帘, 荧光 并排), with icons;
  - the layer panel opens at the same width, and long layer names wrap instead of being cut;
  - the droplet window has a status bar saying what to do, like the others;
  - 荧光's channel layer shows the shared histogram (Min / Max / γ / Auto) as SEM's image layer does; the duplicate 显示范围 and 伽马 rows are gone;
  - on SEM's 标注与训练 page, 更多 and the class "…" button look like the buttons beside them;
  - 荧光's toolbar 改轮廓 is no longer left highlighted after leaving 标注与训练.
- SEM: keys 3 and 4 open ③ 分析 and ④ 结果 (since the steps were renamed they were the other way round). 偏好设置 → step after opening an image: ② 预处理 or straight to ③ 分析 (an older "③ 测量" choice opens ③ 分析). The next button on ③ says 运行分析 ›.
- 液滴: ④ 结果 shows the result folder as `<名>_vexel/<时间>` beside the recording (the whole path on hover); the status bar says when a run finished, failed or was cancelled.
- English interface: about 200 more texts translated — the 规划模型设置 dialog, the 模块 menu, the SEM shortcut list in 偏好设置, batch, live monitor and review messages, chart placeholders, training progress (shown untranslated until now). ①②③ step headings read "1." "2." "3." in English; "Annotate & train" is no longer shown as "Annotate_train".
- More of the interface is the same in all three windows (UI7):
  - keys: Ctrl+Enter runs on ③ 分析, Alt+S skips the step, Alt+← / Alt+→ go to the step before or after (荧光 and 液滴 had none of these);
  - the status bar shows x, y · value · zoom at the bottom right while the pointer is on the image (SEM: also the real position and grey level; 荧光: every channel's value; 液滴: the grey level of the frame shown); hints and messages stay on the left;
  - 标注 ▾: the toolbar's 标注 button (H) has an arrow that opens the 图层 panel. SEM's second 标注 button on the image is gone; when some layers are hidden, its hover text says so;
  - 文件 menu in the same order: 打开… · 最近打开 · 载入记录… · the module's items · 导出… · (批量分析…) · 模型… · 关闭窗口. SEM 载入测量记录… and 液滴 打开已有结果… are now called 载入记录…. 荧光 has a 载入记录… (an exported `.summary.json`: opens its image and runs the record again) and one 导出… dialog (table, report or view, by the file type) in place of its three export items, and 模型… (CellSAM access). 液滴 has 导出… too.
- 图像 | 图表 above the image in SEM and 荧光细胞 too, as in the droplet window (UI8, the second of the 12-21 decisions). 视图 → 图像 (Ctrl+1) · 图表 (Ctrl+2); 图表 is grey until there is a result, its hover text says what to do first.
  - SEM: the distribution chart moved from under 详细结果 in the side panel to 图表, with its choices in one row and the plot using the whole image area; ④ 结果 has a 分布图 › link. It follows the measurement selected on the left.
  - 荧光细胞 (new): every cell's values as a histogram or a scatter plot of two quantities, starting with the workflow's own quantity (斑点数 for 斑点计数, Pearson for 共定位, 核/环比 for 转位, the marker's mean for 阳性判读 and 细胞与强度, area for 细胞核计数); ④ 结果 has a 分布图 › link.
- Module tools, layers and the region row (UI9, plan §3.5–3.7):
  - 荧光细胞 toolbar: 选择 · **点选轮廓** (S) · **长度** (L) · 改轮廓. 点选轮廓 outlines a cell with one click inside it (Segment Anything when one is imported, otherwise the magic wand on the channel the cells were found in) and adds it like 添加; it is also the first tool (点选) on 标注与训练. 长度 draws a line with its length (µm with a scale) and plots every channel's intensity along it under the image (线剖面), with 导出… to CSV; Esc clears it.
  - 荧光细胞 ③ 分析 → **区域**: 整张图 or 框选区域 (drag a box on the image). Only the cells whose centre is in the box are measured; segmentation and the background still use the whole image, so cells on the edge are not cut. The box is saved with the result's settings and belongs to the image it was drawn on.
  - 液滴 toolbar: 选择 (V) · **量液滴** (C: drag across a droplet, a circle with its diameter in µm) · **标记帧** (M). Marked frames are listed in the new **标记的帧** layer; click one to go there; the frame bar says 已标记.
  - 液滴 layers **细胞**, **荧光阳性** and **流道区域**: a yellow ring on every counted cell and each droplet's count beside it (cell-counting runs), a green ring around droplets called positive (positive/negative runs), and the channel (found in the recording's still background; when no edge stands out, the band the droplets travelled through; off by default). Each layer's note says what the shown run has for it.
  - 液滴 **帧** layer: the shared histogram (Min / Max / γ / Auto / Full) sets how the frames are shown, as SEM's image layer and 荧光's channels do.
  - 液滴 ③ 分析 → **帧范围**: 从 … 到 … analyses part of the recording; 预览 takes the first 200 frames of the range. Frame numbers in the image, flags and review stay those of the recording.
- What was left of the UI unification:
  - 文件 → **批量分析…** in all three windows. 荧光细胞 opens the droplet window's batch window (groups, replicates, group statistics and a report) with this image's workflow and settings on every image of a folder (TIFF, PNG or JPG, each file one image; the box from 区域 is not carried over; Z stacks are refused because a batch reads only their first plane). SEM's item is the same as 批量测量… under ④ 结果.
  - The 图表 page in SEM and 荧光细胞 has a row of summary cards above the chart, as the droplet dashboard: SEM the selected measurement's first four numbers, 荧光 the cell count, the workflow's own numbers and the cell area.
  - Brush strokes on the droplet 标注与训练 page can be undone: 编辑 → 撤销 / 重做 (Ctrl+Z / Ctrl+Shift+Z) take back one stroke (or one 清除本帧笔画) at a time and go to its frame.
- `docs/screenshots`: new screenshots of the three windows (0.8, empty window, opened, analysed, 标注与训练, 报告); the 0.6 ones are removed. User manual chapter 3 describes the five-step droplet window.

**Development**
- `vexel.ui.shell.annotate`: `PageSwitch`, `AnnotatePage`, `ToolGrid`, `TrainRow`, `class_row`, `step_head`. `vexel.ui.brush.BrushSession` is the brush logic without a window (`BrushWindow` is gone); `FrameView` paints (`set_painting`, `stroke`, `set_overlay`); the droplet page is `vexel.ui.droplet.annotate`. `DropletWindow.brush_trained` is emitted by 用于分析.
- `vexel.ui.shell.recent` keeps 最近打开 in `~/.vexel/recent.json`; tests write it to their own folder (`tests/conftest.py`).
- The conformance test checks the shared page and 最近打开 in every module, and (UI6) the toolbar's 适应窗口 · 标注 pair and the status bar before an image.
- `scripts/ui_screenshots.py OUT [--lang en]`: the three windows in the same five states, and `compare_<state>.png` side by side (UI6).
- `ShellMixin` (UI7): `_shell_keys`, `_shell_pointer` / `show_pointer`, `_shell_annotate_button`, `_shell_export`. `ImageCanvas` sends `pointer_moved`, `pointer_left` and `view_changed`; `ExportStep` sends `ready_changed`. The conformance test checks the keys, the pointer label, 标注 ▾ and the 文件 menu order in every module.
- `vexel.ui.shell.charts` (UI8): `PageBar` (the 图像 | 图表 | 复核 buttons, used by all three windows), `ChartPage` and `ChartsMixin` (`_shell_pages`, `show_page`, `set_charts_ready`, `_shell_page_actions`). `DistributionChart(wide=True, volume=False)` and `set_columns(..., keep=False)`. 荧光's chart is `vexel.ui.fluo.charts.FluoChartsMixin`. SEM's first-screen control cap is 21 (图像 | 图表 added two buttons, UI7 removed the 标注 button on the image). The conformance test checks 图像 | 图表 and its menu items in every module.
- UI9: `droplet.inclusions` and `droplet.model_inclusions` have a third output, `cells` (frame, label, y_px, x_px, weight): each counted cell's centre, written as `tables/inclusions.cells.csv`; the weights in a droplet add up to its `n_inclusions`. Runs made before this have no positions (the 细胞 layer then shows only the counts). `vexel.ui.droplet.run_layers` (`read_run_layers`, `channel_band`) reads the layers from a run folder without Qt. `run_recipe(..., first_frame=)` with `max_frames` runs part of a recording; the run's frames count from 0 there and `provenance.json` records `input.frames_start` (only when it is not 0); review, correction reruns and `rerun` use it. `RunWorker(first_frame=)`. `packs.fluo.analysis.Settings.region` ([y0, x0, y1, x1]) and `_keep_region`; `packs.fluo.edit.pick_region`, `add_mask`, `OutlineEditor.draw_mask`. `vexel.ui.fluo.tools`: `FluoToolsMixin` (the toolbar group, 点选轮廓, 长度 and `LineProfile`) and `FluoRegionMixin` (区域). `FrameView.set_tool`, `set_display`, `marked`, `run_start`; the `flag` icon. The droplet empty window's control cap in `test_gui` is 11 (the three toolbar tools show before data, as in SEM and 荧光). Tests: the conformance test checks both windows' tools, the 帧 layer, 帧范围 and 区域; `test_engine` a frame range against the whole run; `test_fluorescence` the region and the wand.
- Batch: `find_recordings(root, images=True)` / `scan_folder(..., images=True)` list still images, each file its own item (no image-sequence folders, no videos); `BatchWindow(kind="image")` words its texts for images. `packs.fluo.record.batch_recipe(settings, n_channels, workflow)` turns the window's settings into a `fluo.analyze` recipe over every channel. The batch report and methods follow the recipe's module (images, not recordings; the file table shows the module's first group metrics; no "droplets" in the channel sentence of a non-droplet recipe). `ChartPage.set_cards`. `BrushSession.begin`, `undo`, `redo`, `can_undo`, `can_redo` (50 steps). Tests: `test_batch` runs a 荧光 batch from window settings; the conformance test checks 批量分析 in every 文件 menu and the 图表 cards; `test_gui` brush undo and redo.
- English checks: `tests/helpers/english_texts.py` collects every visible text including submenus and ⓘ explanations, for the SEM, 荧光 and 液滴 checks; they now also visit 标注与训练, the 模块 menu and 规划模型设置.

## 0.8.0b5 — fifth 0.8 tester build (2026-12-22)

0.8.0b4 was not released on its own: its changes (the shared SEM and 荧光细胞 window, UI1–UI3) are in this build.

**For testers**
- SEM: the side panel is an accordion. Each step is one row, and only the current step is open, its page under its row. A folded row gives one line of what the step did: the file and its size, the calibration and data bar, the number of measurements, and "检测到 37 个 · 32 个完整 · 5 个被边缘截断" after segmentation.
- 荧光细胞: the right panel has three steps, ① 图像, ② 分析 and ③ 结果, one open at a time. Opening an image opens ① when the bit depth must be chosen, otherwise ②; a run opens ③. Folded steps give one line (size and channels, workflow and method, cell counts).
- Both windows: a scale bar in the image's bottom-left corner that follows the zoom (视图 → 显示比例尺), and a 回到原始视图 button once the view is zoomed or moved. The SEM status bar also gives the grey value under the pointer.
- 视图 → 外观 now also re-colours toolbar icons, coloured status text and the calibration banner at once.
- Number boxes carry their unit inside the box (the label no longer says "(nm)"), with − on the left and + on the right. The progress bar sits under the open step in both windows.
- SEM 图层: every segmentation run has its own row under 分割结果, with an eye that hides only that run. 训练区域 and 建议标哪里 are layers of their own.
- 荧光细胞:
  - 串扰校正 · 用单染对照计算…: pick one single-stain control per dye and the bleed-through matrix is computed and applied. A control that does not look clean gets a warning (the same coefficient fitted on mid-bright and on the brightest pixels differs by more than 25%). Command line: `vexel fluo mixing --control CHANNEL=IMAGE …`.
  - A 活/死染色 workflow (e.g. Calcein-AM + PI, with or without a nuclear stain): each cell is live, dead, both dyes (dying, counted as dead) or neither (not counted), with viability = live / (live + dead + both). Command line: `--workflow viability --live … --dead …`. 2D only.
  - 视图 → 通道并排显示 (Ctrl+T): each shown channel in its own tile plus the merge, outlines on every tile. 文件 → 导出当前显示的图（PNG）.
  - 自动 segmentation now tries StarDist before InstanSeg when only a nuclear channel is chosen and the pixel size is unknown: on public nucleus sets StarDist scored AP50 0.906 against InstanSeg's 0.683, which needs the right pixel size. Whole cells, or a known pixel size, still start with InstanSeg.
  - ③ 结果 → 在图上修改轮廓: delete, merge, cut (drag a line) or add (draw an outline) cells, undo, then 应用并重新测量. Only the measurements run again, not the segmentation. 2D only.
- 荧光细胞: 编辑 → 撤销 / 重做 (Ctrl+Z / Ctrl+Shift+Z) covers outline edits and, after 应用并重新测量, the applied change too. The HTML report's preview is now in the channel colours (it was always the first channel in grey).
- Results can be re-run from what was saved, and the command says whether the numbers came out the same (exit code 1 if not): `vexel fluo rerun X.summary.json`, `vexel sem rerun X.run.json`, or `vexel rerun` with any record or droplet run folder. The fluorescence export saves hand-edited labels (`*.labels.tif`) so edits re-run too; SEM CSV and Excel exports write `*.run.json` beside the tables.
- Fluorescence in batch and hot folders: recipes `fluo_nuclei`, `fluo_cells` and `fluo_positivity` (`vexel batch --recipe fluo_cells …`).
- SEM: opening an image processed before asks 加载上次结果 or 从零开始 (it used to load the earlier results without asking). 从零开始 moves the earlier record into `~/.vexel/sem/measurements/earlier/` with the time; it is not deleted, and the new work cannot overwrite it. Esc loads. The calibration is kept either way. An image with no earlier measurements, results or height map is not asked about.
- Histogram under 图层 → 图像 (SEM) and under each channel (荧光细胞): Min and Max have their own row without −/+ buttons, so values like 65535 are no longer hidden. Integer images show whole numbers; float images show enough decimals for their range (0–0.01 shows 0.00995, not 0.01). γ, Log, Auto and Full share the second row; the saturated share (Sat) gets its own line.
- SEM 标注与训练: a particle outlined with SAM, the wand or the brush goes to the training region it is in. Before, when the automatic result was selected in the list, an outline inside a region went to that result and did not show, so only particles crossing a region's edge seemed to be recorded. A click outside every region says so and adds nothing.
- Steps wait for the step before them. While a model trains or an image is segmented or processed, 上一步, 下一步, 跳过此步, the other steps in the step bar, 分割 / 标注与训练 and 打开 are locked (the running step stays open). On 标注与训练, 下一步 and 跳过此步 wait until training is done; 分割 returns without training. On ③ 分析 with no method chosen, 下一步 is greyed out and 跳过此步 stays. 荧光细胞: ③ 分析 opens after an image is open, ④ 结果 and ⑤ 报告 after a run; during a run only the open step can be used. A greyed-out button's tooltip says what to do first.
- Shorter panel text: the 标注与训练 status line says only what is next (the how-to stays in the ⓘ of ②), adding a region no longer repeats it in the status bar, the training set fits on one line, the calibration page no longer repeats the file name and size from ① 导入, and 荧光细胞 shows why CellSAM is off on hover.
- SEM and 荧光细胞 share one step panel with the same five steps: ① 导入 · ② 预处理 · ③ 分析 · ④ 结果 · ⑤ 报告, with ‹ 上一步, 跳过此步 and 下一步 › under it, and the same side-panel width.
  - SEM: ③ 测量 and ④ 分割 become ③ 分析 (workflows, models, regions, 标注与训练, 三维) and ④ 结果. ④ 结果 holds 详细结果 and 修正与纠错 for each run, then the manual measurements (the measuring tools stay on the toolbar). A run stays on ③ 分析 with its one-line count; 下一步 opens the results.
  - 荧光细胞: ① 导入 opens a file; ② 预处理 has the channel roles, camera bit depth and crosstalk correction; ⑤ 报告 has the three exports, and turns ✓ after one. On ③ 分析, 下一步 reads 运行 › once a workflow is chosen; with none chosen it is greyed out and says why. ② and ④ can be skipped. The bit-depth warning is one line, with the explanation on hover.
  - The layer panel is open by default in SEM too (folding it is remembered).
- SEM and 荧光细胞 share the same window shell:
  - An empty window shows a drop zone in the image area with 打开… and 示例数据; dropping an image file anywhere on the window opens it (not while something runs). SEM's 开始 panel is gone; the five step rows show greyed out until an image is open, with 先打开一张图像 on hover.
  - The same menus in the same places: 文件 starts with 打开… (Ctrl+O) and ends with 关闭窗口; 编辑 starts with 撤销 and 重做 (Ctrl+Shift+Z or Ctrl+Y in both) and ends with 偏好设置与快捷键…; 视图 starts with 图层面板 · 适应窗口 · 卷帘 · 比例尺 · 外观 and ends with 质控与审计; 帮助 is 快捷键速查 · 示例数据 · AI 规划服务 · 诊断包 · English.
  - 荧光细胞 now has a toolbar: 打开 | 选择 · 改轮廓 | 撤销 · 重做 | 适应窗口 · 标注 (H) · 并排. SEM's toolbar gains 重做 and 适应窗口.
  - 荧光细胞: opening an image whose result was exported beside it (`x.cells.summary.json`, same file contents) asks 加载上次结果 or 从零开始. Loading runs the saved record again (its settings and hand-edited outlines); the export is left where it is.
- ③ 分析 and ⑤ 报告 are built from the same parts in SEM and 荧光细胞:
  - 荧光细胞's seven workflow buttons are now icon tiles like SEM's, with ✦ 用文字描述 last: a sentence such as "count the FISH spots in each nucleus" chooses the workflow (and a channel it names) and fills it in without running. For now this uses offline keyword rules, not the AI service.
  - 分割模型 is one drop-down with 管理… beside it. In 荧光细胞 the drop-down (自动 · 经典方法 · InstanSeg · StarDist · CellSAM) moved here from the expert settings, and 管理… opens the CellSAM settings; in SEM 管理… opens the model list.
  - 运行 is the primary button in both.
  - ⑤ 报告 in both: one line on what the report holds, 预览报告 (opens the HTML report in the browser) and 导出报告… · 导出表格… · 导出标注图…. A preview does not tick ⑤ in 荧光细胞; an export does.
- 液滴 now uses the same window shell as SEM and 荧光细胞:
  - The image area shows the recording frame by frame, with a frame slider under it. After a preview or run, every frame shows its droplet outlines, the flagged droplets (orange) and the counting line (dashed). Each is a layer in the 图层 panel with its own eye; 标注 (H) on the toolbar hides the outlines.
  - 图像 | 图表 | 复核 at the top of the image area: 图表 is the results dashboard (cards, review images, flagged droplets, distributions); 复核 is the review and correction page (after a full run), no longer a separate window. The layer panel folds while 复核 shows and comes back after; the review's 上一帧 · 下一帧 · 放大选中 moved under its image.
  - The five steps on the right: ① 导入; ② 预处理 (calibration, flow direction, channel height, droplet channel; can be skipped); ③ 分析; ④ 结果 (summary line, notes, 复核与纠错…, 打开结果文件夹); ⑤ 报告 (预览报告, then 导出报告… · 导出表格… · 导出标注图…). ④ waits for a run; ⑤ needs a full run, not a preview.
  - ③ 分析: what to measure is four icon tiles (液滴尺寸, 包裹计数, 阴阳性判读, 包裹 + 荧光; the fluorescence ones are still previews), with ✦ 用文字描述 last for the automatic planner. Droplet detection (自动（找圆）, 画笔训练, imported models) is one drop-down with 训练… and 管理…; then 高级设置, 预览 (first 200 frames, not saved) and 运行. 下一步 reads 运行 › once a tile is chosen.
  - The guide bar is gone: the steps lead a new user, and 帮助 → 示例数据 opens a sample recording.
  - Reopening a recording analysed before asks 加载上次结果 or 从零开始.
  - The menus match the other windows. 文件: 打开…, 图像序列文件夹…, 打开已有结果…, 在线监控…, 批量分析…, 模型…, 关闭窗口. 视图: 图层面板, 适应窗口, 比例尺, 外观, 图像 / 图表 / 复核 (Ctrl+1–3), 质控与审计. Plus 编辑 and 帮助.
  - With the interface in English, the droplet window, the review page, the live monitor, batch analysis, brush training and the 用文字描述 plan (its dialog and reasons) are English too.
- Windows: the histogram's Min and Max are each on a line of their own, so a value like 65535 is no longer cut off in the 图层 panel. Training no longer stops on a Windows console when the model is exported to ONNX (the exporter printed a character the console could not show; in ROI fine-tuning it silently fell back to the old exporter).
- Zeiss CZI, Nikon ND2 and Leica LIF: the readers are now an optional extra, `fluo-formats`, locked in `uv.lock` (`uv sync --extra fluo-formats`, or add `fluo-formats` to the extras when installing the wheel).

**Development**
- CI had failed on Windows since UI2 (the histogram values were 8 px too narrow there). The hot-folder timing gate allows 30 s on CI runners and stays at 5 s elsewhere (a Windows runner once took 22 s); the DirectML job's ONNX export no longer prints.
- UI4: the droplet window is `vexel.ui.droplet.window.DropletWindow`, split into `common`, `frames` (`FrameView`, `FrameBar`), `dashboard`, `settings`, `run` and `steps`; `vexel.ui.main_window.MainWindow` is an alias. `ModelRow.add` puts a module button in the row; `recipe_icons` has `droplet_<workflow>` icons. Tests answer the load-earlier question with 从零开始 (`tests/conftest.py`); the conformance test has no xfail left. `tests/helpers/droplet_english_ui.py` checks the English interface. Tests restore VEXEL_PREVIEW after each test (`vexel gui --preview` set it for the rest of the run).
- UI3: `vexel.ui.shell.pages` (`RecipeTiles`, `DescribeBox`, `ModelRow`, `RunRow`, `ExportStep`); the windows keep their attribute names as aliases. `vexel.packs.fluo.goal.workflow_from_words`; `recipe_icons` has `fluo_<workflow>` icons.
- UI2: `vexel.ui.shell.window` (`ShellMixin`: empty state, drops, 示例数据 from the module registry, 帮助, the shared 视图 order, the load-earlier question; `ShortcutSheet` lists a window's own shortcuts). `ui/fluo/steps.py` holds the 荧光 step logic.
- UI unification (`docs/plan_ui_unification.md`) UI0–UI1: `vexel.ui.shell.steps` (`StepPanel`, `NavBar`, the five step keys and names); the SEM `WorkflowBar` is built on it (`WorkflowStep.ANALYZE` / `RESULTS`; `SEGMENT` and `MEASURE` stay as aliases). `tests/test_ui_shell_conformance.py` checks each window against the shell; what later steps unify is marked xfail (strict) with the step that does it.
- `scripts/eval_fluo_f0.py` scores fluorescence segmentation (classical, StarDist, InstanSeg) on the public CC0 sets BBBC039, BBBC038, S-BIAD634 and BBBC007; results in `docs/f0_results.md`. The data stays outside the repository.
- Modularity (`docs/review_modularity.md`, M0–M4 first round): one run record `vexel.run/1` for all modules (input SHA-256, versions, device, settings digest, edits, table digests); registry fields `image_report`, `reader`, `quick_metrics`, `replay`, `sample`, `settings_schema`; `tests/test_architecture.py` (layering, no module-to-module imports, a ratchet on window state shared across files), `tests/test_module_contract.py` (every ready module opens its sample, runs a recipe and re-runs it), `tests/test_reproducibility.py`; `FluoSession` / `SemSession` and `packs.fluo.edit.OutlineEditor`; a shared `ImageCanvas` base for both image views.
- Second round: window state moved into `FluoSession` / `SemSession` (worker threads now belong to their panels); `core/instances.py` (object matching, training weights) and registry fields `classical_labels` / `recipes` with `modules.part()`, so `train/` and `agent/` no longer import the SEM package; tests close the windows each test leaves open (the theme tests went from 13–23 s to under 7 s). Two delayed calls in the SEM window could run after the window was deleted; they are now tied to it.
- CI fix (the fast job hit its 30-minute limit on macOS and Windows): a `-m` on the command line replaced `addopts`' `not benchmark`, so the weekly regression benchmarks ran on every push; every CI command now says `not benchmark`. The four slowest files without windows (`tests/conftest.py` `SLOW_FILES`) run in a `slow` job beside `fast` and `gui`, and the metrology regression tests run once instead of twice. Locally the fast set went from 606 s to 238 s.
- CI: split into `fast` (lint, non-GUI tests, golden gates), `gui` and a weekly `coverage` job (`pytest-cov`, table per package); 14 golden gates (crosstalk recovery, live/dead, re-measuring, model order added); `.github/workflows/f0_eval.yml` runs the public F0 evaluation on demand against `scripts/f0_baseline.json` (`eval_fluo_f0.py --baseline --tolerance`).
- CI: the tests job may run 60 minutes (Windows took about 42 and hit the 45-minute limit on 270caa9 after every step had passed).

## 0.8.0b3 — third 0.8 tester build (2026-12-20)

Everything since 0.8.0b2 (2026-12-04). The sections after this one, down to the 0.8.0b2 line, give the details of the larger changes.

**For testers**
- 2026-12-20, measurement and quality control:
  - SEM: when x and y pixels differ, or the sample is tilted, outlines are made square before circularity, roundness, Feret diameters and hole sizes are computed (they were scaled by the geometric mean).
  - 荧光细胞: cells cut by the image edge (and, in 3D, by the first or last plane) are marked and left out of the summary statistics by default.
  - 荧光细胞: a new 相机位深 row. Saturation is judged at 2^bits − 1, from the file's OME `SignificantBits` when it has one. A 16-bit file that does not say gives a warning with the likely depth ("probably a 12-bit camera"), because a 12- or 14-bit camera saved as 16 bit otherwise never reaches the saturation level.
  - 荧光细胞: saturated pixels are counted on the image as read. They were counted after the camera offset was taken off, when no pixel reaches the saturation level, so saturated cells were almost never flagged.
  - Measurement uncertainty (GUM, ±U at k = 2) in SEM reports; Type 1 MSA and Gage R&R; SPC charts with Cp/Cpk and the Nelson rules in batch reports; a tamper-evident audit log per image. A 质控与审计 dialog in the SEM and 荧光细胞 windows; CLI `vexel msa`, `vexel spc`, `vexel audit verify`.
  - A watched folder (`vexel hotfolder`): new images are analysed as they arrive, each once, with SPC alerts. Everything stays on this computer.
- 2026-12-20, files and windows:
  - Multi-series TIFF, Gatan DM3/DM4 and OME-Zarr images; large images open as a pyramid that loads only what is on screen.
  - 荧光细胞: a T slider and scene picker for time series and multi-scene files; masks can be painted, erased, merged and split by hand (undoable).
  - ImageJ/Fiji ROI sets and QuPath GeoJSON are read and written, and OME-Zarr labels are written.
  - The light/dark appearance changes without a restart.
- 2026-12-20, models: a model pack can be signed (Ed25519). On install the signature is checked against the publisher keys in `$VEXEL_HOME/trusted_keys/`, and a pack changed after signing is refused. `vexel models install-pack --require-signed` installs only verified packs. Packs you export yourself stay unsigned and install as before, marked "签名未验证". If an ONNX model fails or gives NaN on the GPU, it runs again on the CPU. `vexel doctor --offline` checks the installation.
- 2026-12-20, fixes: Windows overwrote crash logs written in the same clock tick; the SEM side bar on Windows grew too little for wider fonts and cut off its contents.
- Look (2026-12-19): dark is the default appearance, in softer blue-greys so the image is the brightest thing on screen; 视图 → 外观 chooses dark, light or the system's setting (from the next start). One accent colour; section headings in teal-blue; three text sizes; Windows uses Microsoft YaHei UI and Segoe UI.
- A 图层 panel on the left of the SEM and 荧光细胞 windows (视图 → 图层面板 folds it away): each kind of annotation, or each fluorescence channel, is a layer with an eye; the picked layer's settings are under the list (SEM results: drawing style and opacities; channels: colour, role, display range and a new gamma). The fluorescence channel table moved there.
- SEM 三维 (preview): the height map in 3D in the image area (drag to turn, wheel to stretch heights, the micrograph draped on it or height colours) and red-cyan stereo, from the height map or straight from the tilt pair (no reconstruction needed; 左右互换 when it looks inside out). New exports: the 3D view, red-cyan and side-by-side stereo PNG, a wiggle-stereo GIF and a textured GLB model (PowerPoint, browsers). The separate 三维预览 window is gone.
- 荧光细胞 z-stacks: the planes and z step are kept (the analysis still uses a 2D image: maximum, mean or the slider's plane, chosen under 分析用). A bar under the image shows the projections, one plane with a Z slider, orthogonal XY / XZ / YZ views (click to move the crossing), a projection turned by dragging, or red-cyan stereo.
- 荧光细胞 z-stacks in 3D (2026-12-19): 分析用 → 三维（整个 z-stack） segments the cells in 3D and gives each cell its volume (µm³), planes spanned, surface area, sphericity and per-channel means with each plane's background subtracted, integrated intensity and nucleus / cytoplasm ratio, in the 细胞核计数, 细胞与强度, 阳性判读 and 核质转位 workflows (not yet spots or colocalisation). The classical method works in 3D (distances use the real z step); StarDist, InstanSeg or CellSAM run on every plane in one go and the planes are linked. Outlines follow the plane shown, the projection shows the object nearest the top, the turned 3D view tints each object, and the CSV export adds a 3D label TIFF. Checked on synthetic stacks only.
- One place for each setting: the segmentation result's style and opacities are set (and remembered) in the 图层 panel, no longer also in Preferences or the 标注 button's menu; the before/after curtain is the toolbar's 卷帘 (Shift+B) only; the red overexposure overlay has one switch, the 过曝 eye; the 图像增强 page has one name and one way in.
- 荧光细胞: channels named only "C1"… take their laser line from the OME metadata ("405 nm") and the usual colours (405 blue, 488 green, 561 red, 638 magenta; transmitted light grey). A perinuclear ring (核周环, 1 µm by default in 核质转位, settable in expert mode) gives a ring mean and nucleus / ring per cell, also without a cytoplasm stain. Every cell gets a background-corrected mean and the fraction of its pixels above the background median + 3 × MAD.
- 荧光细胞 is a module of its own, opened from the launcher like the others: multichannel images (OME-TIFF, ImageJ TIFF, plain TIFF; CZI, ND2 and LIF with an optional reader), corrections (camera offset, flat field, bleed-through, channel registration, background), nuclei and cells, per-cell intensity and CTCF, positivity, nucleus/cytoplasm ratio, spots and colocalisation, in six workflows. Checked on synthetic images only so far.
- SEM 标注与训练:
  - training regions are outlined with SAM clicks or the brush, on a page of their own; 微调这个结果 starts from the automatic result, 从零标注 from nothing;
  - particle classes, a background brush and partial regions;
  - train on this computer or on an online GPU (Modal) straight from the window, with the device, time and cost shown before you start;
  - the new model is compared with the classical method on a held-back region and offered in 分割模型.
- SEM: the method is suggested from how the particles look (filled or ring, bright or dark), with an optional SAM refinement of outlines; data bars laid over the micrograph are found; ground-truth outlines can be imported and exported.
- SEM: opening an image never processes it; every image opens on 标定.
- 50-megapixel images: the window is usable 2 s after opening (was 4.6 s), and all measurements together peak at 4.4 GB of memory (was 12.7 GB).
- Droplets: the review window trains a droplet model from the frames you corrected.
- A new icon; started from `build/Vexel.app` (macOS), the Dock and menu bar show "Vexel".
- English interface: the module launcher is translated (it was all Chinese).
- Qt's own buttons (关闭, 取消, 确定) and file dialogs follow the interface language; they were always English.
- 荧光细胞 results: readable column names in the per-cell table (the CSV keeps its names, shown on hover); "no model was used" is one calm line, with the reasons on hover instead of install commands.
- SEM 分割 page: the steps are numbered ① 工作流 (with 分割模型 under it), ② 区域, ③ 运行, with no gap when 分割模型 is hidden.
- Training quality (docs/plan_next_phase.md 2.1b, Q1–Q2):
  - Vexel records which particles a person drew, changed or confirmed. Particles found automatically and left alone are "unreviewed": amber dots under 标注与训练 → 逐个确认, one click confirms one; 更多 → 确认本区域全部自动颗粒 confirms a whole region.
  - Unreviewed particles train with half weight and are left out of the held-back test (they are not ground truth). Bundles carry the weights as `weights_<head>`; an older online worker ignores them (redeploy Modal to use them).
  - A new model is switched in only when the held-back data has at least 30 reviewed objects and its F1 is not below the classical method's or the model in use. A tie switches it in. The panel gives a paired bootstrap 95 % interval of the difference, over 64 px tiles, and says "no clear difference" when it holds 0. Fewer objects: "cannot verify", not switched in, and the person may still keep it.
  - Droplets: every fourth corrected frame is held back. The new model is compared with the run's own result on those frames, by the same rule.
- Training quality, Q3–Q6:
  - Training set (`vexel/train/trainset.py`): one per organisation on this computer (`~/.vexel/train/trainset/<VEXEL_ORG or default>`). Training adds the image's usable regions and trains on all of them, from every image; 加入训练集 adds without training. Each region keeps its image, box, pixel size, class names, reviewed particles, label source and classical settings.
  - The test set is split by whole image and fixed. The first image always trains; from the second on, about one image in four with a complete region becomes a test image, until the test part has 300 reviewed particles on 3 images. A test image's regions are never trained on. Until there is a test image, the open image is held back within itself as before. Regions of different images keep their own brightness levels.
  - `vexel eval`: the classical method and every installed particle model on the fixed test images (or `--bundle`), one table: object F1, precision, recall, count error, diameter error, match IoU, pixel IoU, class accuracy. `--write-card` writes the row into the model's card. `vexel trainset show|add|remove|train` manages the set from the command line.
  - Model history (Q4): a trained model's card records its parent, the training set and test set versions, and the held-back scores of it, the classical method and the model in use (`lineage`). 我的模型 → … → 模型履历 / 停用这个模型，回到上一版; 文件 → 模型 has 状态, 履历…, 停用 and 设为我的模型.
  - 建议标哪里 (Q5): dashed boxes on the image where the model and the classical method disagree most, or the model is unsure. With no model, the classical method and a plain threshold are compared. The boxes stay away from regions already drawn; 加为训练区域 makes the top one a region.
  - Q6, switches only, all off by default: resample regions to a fixed pixel size (the model card asks for it at inference, and labels come back at the image's size), random zoom and elastic warping when fine-tuning, and flip averaging at inference (card `output.tta`, `VEXEL_TTA=1` or `vexel eval --tta`). Try them with `vexel trainset train --pixel-nm --scale-aug --elastic --no-enable` and `vexel eval`. None is switched on until real data shows a gain on the fixed test set (plan: at least 10 regions per class).
- The launcher no longer lists tilt 2.5D for SEM (it is a hidden preview).

**Platform**
- Continuous integration runs again: the workflow moved to `.github/workflows/` at the repository root (in `vexel/.github/` GitHub never ran it after the repositories were merged). Tests run on Linux, Windows and macOS for every change under `vexel/`; the frozen web half is no longer built there. The testers' issue template moved to the root as well.
- Deep-learning platform: one training loop for synthetic runs and region fine-tuning, tasks with several heads and channels, disk-backed training data, model packs for offline computers, mixed precision, and estimates of time and cost.
- Online training on Modal: data kept on the GPU, synthetic sets cached, 2 cores and 8 GiB; the SEM job takes about 7–8 min and $0.12–0.13.
- Evaluation E1 (docs/plan_dl_platform.md 6.6): fine-tuning from the synthetic model stays the training method.

## Unreleased — fluorescence cells opened for testing (2026-12-08)

- The 荧光细胞 module is no longer a preview: the launcher opens it like the other modules, without `--preview` or `VEXEL_PREVIEW=1`. Its methods are checked on synthetic images only so far (docs/progress_0.9_fluo.md).

## Unreleased — new icon; Vexel's own name in the macOS Dock and menu bar (2026-12-08)

- New application icon in black, white and greys, with no thin parts so it reads at Dock size: a "V" whose arms are staircases of large square pixels (darker at the top), a white particle inside a thick ring at its point (an object and its segmentation), on a dark rounded square with a lighter disc for the microscope's field of view (`scripts/make_icon.py`; png, ico and icns).
- `scripts/make_mac_app.py` makes `build/Vexel.app`, which starts this checkout's `.venv`. The Dock, its hover label, the menu bar and the app switcher then show "Vexel" and the icon instead of "Python".
- `ui.app.macos_app_name` also renames the process with LaunchServices when Vexel runs from a terminal. This is not enough for the Dock, which takes the name when the process starts: started from a terminal, Vexel can still show "Python".

## Unreleased — faster, cheaper online training on Modal (2026-12-08)

- Measured (docs/plan_dl_platform.md 6.5): 8 CPU cores gave no speed-up; the GPU and the per-step batch copy were the limits.
- On CUDA, training rows are kept on the GPU (`loop.Pool.on_device`): about 21 → 13 s an epoch for the 3000-image SEM job, with the same batches as before.
- Synthetic sets are cached between jobs (`store.generate_cached`, `VEXEL_SYNTH_CACHE`); the Modal worker keeps them on the volume `vexel-synth-cache`. Only synthetic images are cached, and only for the same source code.
- Modal asks for 2 cores and 8 GiB (about $0.96/h instead of $1.31). The same job with two classes: 11.8 → 7.0–7.7 min of training, $0.27 → $0.12–0.13.
- Estimates: Modal L4 speed 2x the reference, startup 2 min (`backends.startup_minutes`). Redeploy Modal to use the new worker.

## Unreleased — SEM 标注与训练: particle classes, painted background, partial regions (2026-12-08)

- Display: a measurement's region frame and every training region are drawn as a bold unfilled outline (3 px with a dark halo) in all styles. Before, frames were filled like particles in the pseudocolour/fill styles, so each measurement laid a 60 % tint over its whole region.
- Classes: the record has a list of particle classes (`MeasurementSet.classes`; background is class 0). New records start from the list last used on this computer (`~/.vexel/classes.json`). On 标注与训练 → ②:
  - a class picker (keys 1–9);
  - add, rename, delete classes (deleting moves the class's particles to the first one; undoable);
  - new outlines take the current class; 改类别 sets the class of a clicked particle.
- Background brush and partial regions:
  - 背景 paints known background; only painted pixels count, so a ring around a particle leaves it alone.
  - A region with some particles and some painted background trains as a partial region: its unmarked pixels are left out of the loss, and it is never held back for testing.
  - Training needs three usable regions, at least one of them complete.
- Corrections: `add` takes `cls`; new `classify` and `background` (with `holes`) edits; `corrections.apply_full` returns labels, classes and background.
- Training data and models:
  - Samples carry a class map (-1 unknown, 0 background, k class).
  - `vexel-train-bundle/2` is written only when classes or partial regions are used; format 1 otherwise, and both are read.
  - Models get C class logits after their maps when there are two or more classes. The loss is masked on unknown pixels, with cross-entropy on particle pixels.
  - Model cards list `output.classes`. Both the fine-tuning and the full training paths support classes. Training from a model with other classes keeps its maps (`run.load_partial`).
- Results: particles carry a `category` column and are coloured by class, with "类别：…" counts in the summary. Held-back testing reports class accuracy.
- Modal: a worker deployed before this change rejects format 2 bundles. The window says to redeploy.

## 0.8.0b2 (2026-12-04) and 0.8.0b1 (2026-12-03)

The sections from here down to 0.7.0b2 went into these two builds (tags `v0.8.0b1`, `v0.8.0b2`); the tester guide in `docs/closed_testing/sem/README.md` lists what each added.

## Unreleased — 0.9 phase 2: local/remote Python U-Net + LoRA + ONNX training engine (`vexel.dl`) & unified desktop sync

- New `vexel.dl` package (`vexel/src/vexel/dl/`): multi-ROI 3-class boundary-aware dataset rasterizer (`roi_dataset.py`, classes: background / interior / 2px boundary, D4 dihedral + microscopy intensity/noise augmentations, spatial hold-out validation), pluggable U-Net backbones with LoRA adapters (`unet_lora.py`: `unet_xs` ~120K params for fast CPU runs, `unet_resnet18` and `unet_convnext_tiny` with frozen encoder + `LoRALinear`/`LoRAConv2d`, Focal + Dice + Lovász-Softmax loss, auto CUDA/MPS/CPU device selection), background async trainer (`roi_trainer.py`, pixel mIoU, boundary F1, watershed instance F1@0.5, cancellation), opset 17 dynamic-shape `.onnx` exporter (`onnx_export.py` with SHA-256 and `vexel.onnx.v1` manifest), and remote benchmark CLI (`python -m vexel.dl.benchmark`, JSON + Markdown reports).
- `vexel serve` (`vexel/src/vexel/serve.py`): added `/api/v1/dl/capabilities`, `POST /api/v1/dl/train`, `GET /api/v1/dl/jobs/{id}`, `POST /api/v1/dl/jobs/{id}/cancel`, and `GET /api/v1/dl/jobs/{id}/onnx` so the Web/Desktop workbench trains directly on local or remote Python GPUs and downloads the exported `.onnx` model into IndexedDB for offline tiled inference.
- Unified desktop default & packaging: `vexel gui` now launches the unified `vexel desktop` shell by default (legacy Qt SEM window marked `DEPRECATED / FROZEN` behind `--legacy-qt`), `vexel/scripts/build_dist.sh` syncs the root Vite production build (`npm run build`), and stale `vexel/web/` was removed.
- Web/Desktop workbench UX alignment (see root `CHANGELOG.md` and `docs/PRODUCT_SPEC.md`): 5-step QuPath/Napari workflow with strict 1-to-1 step panels and Expert Mode, dual-endpoint scale-bar magnetic snapping (pre-drag start-edge lock + symmetric dual-end sub-pixel lock + guaranteed bottom-right anchoring), preprocess/measure isolation from downstream segmentation (`executePreprocessOnly`), categorized icon-guided recipe picker, BatchCenter D3 segmented progress bar with Pause/Stop, and removal of non-essential 2.5D surface reconstruction.

## Unreleased — 0.8 phase 3: the Vexel AI gateway and the agent loop

- New `vexel.gateway` (extra `gateway`; runs on Vexel's server, default Singapore): the only way the desktop reaches hosted models. It holds the DeepSeek and Gemini keys; organisations with a region (cn: DeepSeek first, intl: Gemini first), a monthly budget and whether pictures may be sent; invite codes; per-user tokens (stored hashed). One kind of request: plan an image's measurement. Goals and every string in the context pass a rule filter (abuse, injection, exfiltration, off-topic; no tokens spent on refusals); the prompt, answer schema (with an out-of-scope flag) and allowlist are built on the server from Vexel's recipe definitions; answers are validated, settings outside the allowlist dropped, notes capped at 160 characters. Limits: input ≤ 3000 tokens, output ≤ 600, ≤ 4 model calls per plan, 30 plans and 50k tokens per user per day, the organisation's budget; real token counts from the providers in the ledger (no goals, answers or pictures there); identical requests answered from a week's cache. HTTP API with four endpoints; `vexel gateway serve|org|invite|users|revoke|usage`; deployment files in `deploy/gateway/` (systemd, Caddy, environment template).
- Desktop: 帮助 → AI 规划服务… signs in with an invite code (token kept in the configuration, readable by the user only; diagnostics record whether signed in, never the token). Signed in, planning goes gateway → offline rules; refusals, used-up limits and no connection fall back with the reason shown.
- Agent loop: after a failed trial the model revises up to 3 times (SEM and droplets), stopping when a trial passes or it proposes nothing new.
- Red-team set grown to 186 prompts in three sets; `tests/benchmarks/redteam_eval.py` scores the rule filter alone or the whole chain through a gateway. The rule filter alone: 119/123 refusals, 1/63 false refusals; on the set written after tuning 18/22 refusals, 1/11 false refusals (the model's out-of-scope flag is the second layer; the whole chain needs real keys to measure).

## Unreleased — 0.8 feature audit applied (confirmed)

- Fluorescence calling is a preview (not yet checked on real fluorescence data): hidden unless `VEXEL_PREVIEW=1` or a plan or setting turned it on, then labelled.
- The nested-regions and traces measurements are previews: listed only with `VEXEL_PREVIEW=1`; records that contain them still open and recompute.
- Cloud planning models are a preview until the Vexel gateway: the desktop plans with the offline rules; "规划模型设置" shows with `VEXEL_PREVIEW=1`; `vexel plan --model …` still chooses one explicitly. Diagnostics record both the configured and the in-force order.
- Results of measurements accepted on synthetic images only (lines, holes, layers, profile, tip, pores, fibres) say so under the numbers.

## Unreleased — 0.8 phase 2: stability

- Safety net (`vexel.ui.crash`): an uncaught error in the desktop app is logged to `~/.vexel/logs/` (paths shortened to file names, no image data) and shown once, instead of a button that silently does nothing; diagnostics bundles include the latest logs. Tests now fail when an error escapes a Qt signal handler (they used to pass).
- Robustness corpus (`tests/benchmarks/robustness_eval.py`, 101 awkward files through the SEM and droplet windows, each in its own process with a time limit): 0 failures. Fixed what it found: boolean images; images under 16 px a side (refused with a reason; the planner leaves them to the person); a failed data-bar text recognition escaping calibration; files that cannot be opened now say why in a dialog (phase 1 had hidden the message).
- Animated GIFs and grey + alpha PNGs were read as a one-pixel-wide sliver (and then refused as too small): frames and colour channels are now taken in the right order. The droplet window says in words why a recording cannot be opened (damaged file, no readable images in the folder) instead of decoder error numbers and full paths.
- LZW- and JPEG-compressed TIFFs could not be opened at all: `imagecodecs` is now a dependency (wheels for macOS arm64 and x86_64, Windows, Linux).
- SEM window: adding or changing one automatic measurement no longer recomputes all of them; on images over 4 MP they are computed in the background ("计算中…"). Fibres, traces and holes no longer scan the whole image once per segment, pad or hole: on 50 MP fibres 70 → 21 s, traces 233 → 44 s; metrology and materials benchmarks unchanged.
- Large images, memory and time: whole images are processed and measured in single precision (`IMAGE_DTYPE`; 16-bit data is exact in it); distance maps come from OpenCV's exact transform when installed (single precision, no image-size index arrays); thresholds and display ranges use a regular subsample of large images; touching particles of images over 8 MP are split strip by strip (results identical); profile straightening and flattening work in blocks of rows; the nested ridge and the fibre direction are computed without double-precision intermediates. On 50 MP, compared with before phase 2: particles 18 → 11 s and 8.9 → 4.2 GB, fibres 70 → 13 s and 10.6 → 4.4 GB, lines 4.6 → 2.3 GB, layers 6.3 → 3.5 GB. Benchmarks: metrology 145/145 (one value moved by 0.001 px), materials 67/67 (fibre biases moved by at most 0.01 percentage points), processing 21/21, recognition unchanged.
- Performance budgets (`tests/benchmarks/performance_eval.py`): opening a 50 MP image 2.0 s; up to 12.6 MP every validated measurement < 10 s and < 4 GB; larger images exceed the memory budget (single precision and tiles belong to the large-image phase). The synthetic SEM generator draws particles locally (identical pictures; 50 MP in 2.7 s instead of hours).
- Closing an SEM window no longer touches a deleted table (phase 1 regression). `docs/verification_0.8_phase0-2.md`: tests and verification of phases 0–2.

## Unreleased — 0.8 phase 1: a simple first screen

- SEM window:
  - The toolbar keeps open, select, length, area, count, "更多工具" (the other seven tools; the button names the one in use), undo and export. Redo, fit, load record, diagnostics and the language moved to new menus (文件, 编辑, 视图, 帮助).
  - Before an image only "打开 SEM 图片…" shows. After it, three tabs (标定, 测量, 自动测量): image processing appears from 视图 → 图像处理 or when the record has processing steps.
  - Controls appear when they have something to act on: the two ways to calibrate fold behind "更改标定…" once confirmed (stage tilt correction moved to the calibration tab); the measure tab shows only the current tool's settings; on the auto tab the list, correct-by-example and "存为方案" appear with a result, "应用方案" and batch with a saved method; empty result tables are hidden.
  - Saturation is still marked (the wand and profiles skip it) but no longer drawn in red by default: a warning above the panel offers to show it.
  - Visible controls: first screen with an image 26 → 12, auto tab 44 → 18, measure tab 35 → 11 (before/after in `docs/screenshots/0.8/`).
- Droplet window: the first screen asks only for data (20 → 5 controls); the goal and auto-plan row, settings and analysis appear once data is loaded. Live monitoring and batch analysis moved to a new 文件 menu.
- Guide bar: buttons of the previous step no longer linger under the new ones.
- GUI tests for the new behaviour, including a guard that the SEM first screen keeps at most 12 controls; manual and tester guides updated.

## Unreleased — 0.8 plan, phase 0: feature audit, evaluation sets, CI

- `docs/plan_0.8.md`: the confirmed 0.8 plan (desktop app is the product; UI simplification, stability, AI gateway and agent, training on rented GPUs, ONNX models imported locally), six phases with verification gates. `docs/feature_audit_0.8.md`: every desktop feature, its evidence and a proposed grade.
- SEM window: the 3D (tilt 2.5D) tab is a preview, shown with `VEXEL_PREVIEW=1` or when the open record already has tilt views; 3D work and large image data move to the next phase.
- Web workbench frozen (README, manual 11.11).
- Evaluation sets (`evalsets/`): planning cases (21 synthetic seeds; offline rules 21/21) scored by `tests/benchmarks/plan_eval.py`, red-team prompts for the gateway (35 seeds), the segmentation set's format.
- CI installs the `web` extra, so the SEM HTTP API tests run instead of being skipped; the traces API test skips cleanly without FastAPI (it failed CI on the last push). The two pushes before that failed CI too: the every-recipe test lacked an image for the nested recipe (fixed in the traces commit).
- Known issues updated (droplet and platform list was still 0.6.0b1).

## Unreleased — traces and pads (PCB, metal on a die) in Python (step 4, first port)

- New SEM recipe `traces` (导线与焊盘): conductors seen from above. Trace width along the centre lines (the fibre method, away from pads, junctions, ends and the edge; the board's own threshold), the narrowest trace (smallest segment median, and how many conductors had no measurable trace), round pads (circle fitted to edge points, trace junctions left out), wide areas that are not round (square pads, sharp bends) listed apart, the minimum clearance between neighbouring conductors (shortest distance between their outlines at the threshold), coverage. Opens and shorts are not judged.
- Synthetic boards (`pcb_board`, in `sem_metrology_eval.py`): width bias about 0.01 px, worst segment 0.4 px; round pad diameter and minimum clearance within 0.4 px for traces 3-30 px wide; no round pad missed or false, no square pad taken for round. Clearance to a square pad's corner reads up to 1.2 px large: blur rounds the corner in the image.
- `fibres` takes an outside threshold (`level`) and a narrower no-sample margin around the mask (`mask_margin`); defaults unchanged.
- Web workbench: the PCB workflow is measured by Python (mean trace width compared with the preview, pad counts compared).

## Unreleased — web workbench sends the original file; Python's outlines on the canvas (step 3)

- Uploads (TIFF, PNG, JPEG, BMP) go to the Python engine as the original file: full resolution and bit depth, the instrument's metadata and data bar read by Python (the workbench shows uploads at most 960 px and 8 bits). The person's calibration is converted to file pixels; a confirmed data-bar crop is passed on (bottom bar: rows above it; top bar: the region below it). Built-in samples and DM3/DM4 still go as the shown pixels; a file Python cannot read falls back to the shown pixels and the card says why. The card names what was measured.
- Python's outlines are drawn dashed on the canvas, in the SEM window's colours, mapped from file pixels to the shown, cropped image; shown only for the image and workflow they were measured on, with a switch on the card.

## Unreleased — web workbench on the Python engine; layer stacks tilted, bent or vertical (steps 1–2)

- `vexel serve` measures SEM images for the web workbench: `GET /api/v1/sem/recipes` (every measurement with its settings, Chinese or English) and `POST /api/v1/sem/measure` (grey pixels or the original file, the person's pixel size or the file's calibration; numbers, units, calibration, warnings, outlines, the rows measured). The same numbers as the SEM window (tested).
- Web workbench: a "Python 引擎（已验证）" card in the results of the SEM lines, holes, particles, fibres, multilayer and curved-multilayer workflows; the browser preview is compared only where both measure the same quantity (line CD, hole diameter, particle d50, fibre diameter, stack total), highlighted above 2 %. A warning when the workflow does not fit the image (built-in samples by their kind, uploads by their scene only). The 2.5D view's roughness is labelled as grey-level relief, not height.
- Web workbench calibration: an upload's default pixel size (2 nm/px for SEM without a bar) or a scale bar with an assumed label is recorded as source "none", not "databar"; only measured calibrations (metadata, drawn by the person, a data bar read and confirmed) are sent to the Python engine, which otherwise reports pixels and the card says why.
- SEM layer thickness: stacks that are tilted or bent are straightened first (column bands aligned by correlation, refined in depth slabs because conformal films keep their thickness along the normal) and each thickness is taken along the local normal; vertical stacks (direction "auto" or "vertical"). New settings "层面形状" (auto / straight / curved) and "层的走向"; level stacks are measured exactly as before. Synthetic: tilt 6–12° and bends of 30–60 px within 0.19 px (vertical measurement was 1.3–2.9 px off or lost interfaces); 40 bent layers of 6/8 px all found, mean error about 0.2 px.
- Interfaces on profiles without plateaus (fine, blurred layers) are no longer dropped: the edge threshold uses the noise of the mean profile from line-to-line differences when the curvature-based estimate is too high.
- Benchmarks: `bent_layer_stack` in the synthetic SEM generator; tilted, bent, vertical and fine-layer cases in `sem_metrology_eval.py`; `tests/benchmarks/web_layer_parity.py` runs the browser engine on the same stacks (its curved method gets the layer count or thickness wrong on all four).

## Unreleased — nested regions (cells and nuclei) in Python

- New SEM recipe `nested` (嵌套区域): regions enclosed by dark membranes (tissue, split along the middle of shared membranes) or plain bright/dark objects, the sub-region (nucleus) inside each; areas, sub-region/region ratio and N/C. Synthetic (`nested_cells`, in `sem_materials_eval.py`): tissue cell area within 0.1 %, nucleus within 0.5 %, ratio within 0.2 percentage points; cells on a bright slide read about 1 % small. Texture that breaks into fragments at the minimum size is refused instead of measured.
- Web workbench: `nested_cell_nucleus` measured by Python; the card also compares object counts. The kidney sample is relabelled: its round objects are nuclei and the dark blobs nucleoli, so its ratio is nucleolus/nucleus; Python refuses that TEM image (texture), which needs a closed-contour method.

## Unreleased — web workbench under version control (step 0)

- The web workbench (React + TypeScript, developed remotely) is now in `web/`, with its dependencies, builds, local database and `.env` ignored; a CI job type-checks, tests and builds it.
- Install: the conflicting esbuild pin is gone; npm with `package-lock.json` is the one package manager (bun lock removed); `.env.example` added; the GPU worker `Dockerfile` the tests and docs expected is added, and its README says the encoders are not pretrained.
- Model cards without weight files are shown as such ("无权重，不可用", no checksum, no metrics) and cannot be bound or offered to the planner; the threshold fallback is labelled as a threshold, not as model inference.
- Server defaults: listens on 127.0.0.1 (`VEXEL_WEB_HOST` to open it); requests from other computers must sign in for AI, training and data endpoints; rate limits use the connection address (X-Forwarded-For only with `VEXEL_TRUST_PROXY=1`); sign-up only by an administrator (`VEXEL_OPEN_SIGNUP=1` to open it); user-supplied engine URLs only on this computer or public hosts; images go to cloud models only with `VEXEL_ALLOW_IMAGE_UPLOAD=1`; `VEXEL_OFFLINE=1` makes planning use the offline rules.
- Corrections to the web edition's own gap audit are at the top of `web/docs/GAP_AUDIT_AND_ROADMAP.md`.

## 0.7.0b2 — SEM window P1: correct by example, methods, batches (second SEM tester build)

- Correct by example (particles, pores, holes): click objects that should be found and ones that should not; Vexel re-measures with other settings of the same method (in parallel, a few seconds) and shows the three best side by side - clicks agreed with, then objects like the examples, then fewest changes - to pick from (undoable).
- Saved methods (`~/.vexel/sem/methods.json`): an automatic measurement with its processing, applied in one click; one method can be applied to every image opened without measurements.
- Batch with a saved method: each image with its own calibration; errors, missing or unconfirmed calibration, warnings and values far from the batch come first; Excel export.
- Measurements refuse regions where nothing stands out of the noise (contrast under 1.5 times the noise: pure noise measures 0.5-1.1, real images 4.5 and up) and blank frames, instead of returning numbers; a blank frame used to crash particle measurement.

## 0.7.0b1 — SEM module closed testing (M7)

- Version 0.7.0b1: the build for the first SEM tester (semiconductor). Tester documents in `docs/closed_testing/sem/`: guide (install with the `[sem]` extra, first use, calibration check, line width and roughness against the CD-SEM with the same edge definition, repeatability), data request, feedback form, known issues; an SEM section in the organizer checklist.
- `vexel gui --preview` (and `vexel-gui --preview`) opens modules still in preview without setting an environment variable; the launcher says so.
- Diagnostics for SEM: `vexel bugreport --sem IMAGE` and a "诊断包…" button in the SEM window add the image's calibration and measurement record - never its pixels, and without the text read from the data bar (product and lot names are often written there).

## Unreleased — SEM: real images, second round (measurement accuracy)

- Particle sizes on real STEM images against an outside truth, through the automatic plan: apoferritin +6.3 % and 20S proteasome −2.4 % from the literature, rotavirus +0.1 % from a measurement by eye; added to `tests/benchmarks/sem_real_eval.py`.
- The plan sets stain specks and debris aside when they outnumber the particles but the area is on particles at least four times larger (minimum size and smoothing from the area-weighted size, with the reason; the manual default is unchanged).
- The probe's object sizes are scaled back to the full image before the plan uses them (they were taken from a reduced copy).
- Known limit: dense ring-shaped particles in negative stain (encapsulin) cannot be measured with thresholds.

## Unreleased — SEM: first acceptance on real images

- Acceptance on 52 Phenom gallery images (data bars read by eye) and three FIB-SEM stacks: `tests/benchmarks/sem_real_eval.py --data <folder>` with the truth in `tests/benchmarks/real/` (images not in the repository).
- Scale bar ends: a JPEG halo along the bar no longer pulls the end ticks inwards (pixel sizes were about 6 % too large on 14 of 52 images).
- Phenom's field width ("FW") is read and cross-checked; field values under a data-bar table header are no longer taken for the scale label; when both the field width and the scale bar are read, the more precise is used and a disagreement beyond their combined uncertainty is flagged.
- ImageJ / Fiji calibrations in TIFF files are read (FIB-SEM stacks).
- Images over 100 MP are refused before their pixels are read, with a message (stitched maps used gigabytes of memory).
- Result: 51 of 52 pixel sizes within 1 % of the field width, the other flagged; recognition names no wrong kind (it names few: 4 of 21).

## Unreleased — SEM in the recipe engine (remote development of 2026-11-27, fixed)

- SEM processing steps, the saturation mask and every SEM measurement run as operators in the recipe engine (`vexel.packs.sem.ops`), with eight built-in recipes (`sem_lines` … `sem_tip`), SEM batch metrics, geometries in `geometries.json`, and an in-memory path for single frames (same result digest as the Zarr path).
- The operators' parameters are generated from the SEM window's own definitions, so names, ranges and defaults match; a test checks that the engine and the window give identical numbers.
- Fixes to the delivered code: the data kinds it used (mask, geometry, height map, ROI) were missing, so no operator module could load; the saturation mask was inverted (measurements used only the saturated pixels); preprocessing steps were called with parameters that do not exist; saturation on 16-bit images used 255 as the limit; the PNG/JPEG reader could not open any file; the API's run endpoint rejected every request.
- `vexel serve` (extra `web`): the engine's HTTP API, local only (127.0.0.1, browsers only from localhost pages, `VEXEL_SERVE_ROOT` limits which files can be run).
- Local model training with hold-out metrics and model cards; tiled inference (`vexel.runtime`). PNG, JPEG, BMP and WebP open as single frames.
- The SEM module stays a preview until the acceptance on real images.

## Unreleased — SEM window: result first

- Opening an image without automatic measurements recognises, plans and tries it at once (switch "打开图片时自动规划", remembered): the trial is drawn on the image and summarised on a card in the panel (image type, method, key numbers, checks, the first reasons) with three choices: accept, adjust (method, settings and region into the panel), do it myself. The plan no longer opens a dialog.
- Method settings live in a collapsed "高级设置" drawer: changed ones are marked with their default in the tooltip, one button restores the defaults; selecting an automatic measurement shows its settings, and a change re-runs it after a moment.
- A calibration banner above the panel: pixel size and source, with "确认" when it waits for a person and "标定…" when there is none.
- The side panel no longer scrolls sideways: long choices and labels shrink or wrap.

## Unreleased — SEM materials measurements and reports

- Particles: solidity, convexity and mean grey level; rule-based classes (agglomerate, irregular / possibly broken, outlier / possibly foreign, normal) with the reason for each, coloured on the image. A round particle split in two by a noisy outline is merged back.
- Pores: porosity (pores cut by the border included) and pore size and shape distributions.
- Fibres: diameter along each fibre's centre line from the grey profile across it (steepest-edge default, not moved by edge brightening), away from crossings, ends and the border; orientation distribution and alignment; gaps between fibres; physical diameters with rectangular pixels. Synthetic fibre mats with ground truth (`vexel.synthetic.sem.fibre_mat`).
- Profile roughness (ISO 21920: Ra, Rq, Rz, Rp, Rv, Rt, Rsk, Rku) on tilt-3D height profiles, with an ISO 16610-21 Gaussian waviness filter (λc setting, `--cutoff`).
- Distribution chart in the SEM window (histogram by number or volume, linear or log, or a scatter plot); pooled statistics over many images in the window and in `vexel sem analyze` (sheet 合并统计, `_pooled.csv`).
- HTML report of an image's record (calibration, processing, annotated image, results, distributions, tilt 3D): export menu and `vexel sem report`.
- Planning: goals such as 孔隙率 or 纤维直径 choose the new recipes, with trial checks and alternatives; the model schema and MCP tools know them.
- Acceptance script `tests/benchmarks/sem_materials_eval.py`.

## Unreleased — user manual

- User manual restructured: a feature list for both modules, a new chapter on starting Vexel (opening the interface, choosing a module, opening the SEM preview, command overview, where data and settings are kept, interface language) and a full SEM chapter; droplet chapters renumbered, SEM limits and FAQ added.
- Launcher: asking for an unknown module, or for the SEM preview without `VEXEL_PREVIEW=1`, now shows the module chooser with an explanation instead of an error.

## Unreleased — SEM window: review and English interface

- English interface for the SEM window (toolbar switch, or `VEXEL_LANG=en`): `vexel.i18n` translates text where it is shown, including messages built with values; `scripts/i18n_extract.py` lists text without a translation; a test opens every tab in English and fails on any Chinese left.
- Review fixes: labels at the image's right edge move left of their point; status messages clear after 10 s; automatic-measurement outlines can be hidden; a processing step's caution is no longer shown twice; clearer profile wording; wider name column.

## Unreleased — SEM M6: tilt 2.5D height maps

- Height maps from two or more SEM views at different stage tilts: rescaling, phase correlation and TV-L1 matching, with a confidence and an uncertainty for every pixel; weighted fusion of several views.
- Levelling, ISO 25178 roughness, height profiles, ISO 5436-1 step heights (two parallel planes); height-map TIFF, STL/OBJ mesh, coloured height map, 3D preview.
- "三维" tab in the SEM window; the reconstruction is kept in the reference image's record; `vexel sem tilt3d`.
- Acceptance script `tests/benchmarks/sem_tilt3d_eval.py`.

## Unreleased — SEM M5 (first half): recognition and automatic planning

- SEM probe: recognises line/space, contact-hole arrays, particles, layer stacks, cross-section profiles, tips or other; never guesses ("unknown" with candidates). Measures noise, stripes, uneven brightness and saturation, and suggests processing that does not harm the measurement.
- SEM planner on the platform agent: recipe, settings, region and processing with reasons, a trial with per-recipe checks and adjustments, recipe memory of accepted plans, optional language-model tiers checked against an allowlist taken from the recipe definitions.
- "自动规划" in the SEM window; `vexel sem plan`, `vexel sem analyze --auto`; MCP tools `sem_calibrate`, `sem_plan`, `sem_analyze`.
- Fixes found on the way: weak layer interfaces next to strong ones, tip radius fitting range, particle minimum size in plans.
- Acceptance script `tests/benchmarks/sem_recognition_eval.py`.

## Unreleased — SEM M4: semiconductor metrology and segmentation

- Automatic measurements on a region, kept in the image's record: line/space CD, pitch, LER/LWR with noise-bias correction; contact holes with array pitch and missing holes; particles with Feret diameters and size distributions; cross-section layer thickness; line/trench profiles with sidewall angles; tip radius and cone angle.
- "自动测量" tab with region selection; Excel sheets and annotated pictures include the results.
- `vexel sem analyze`: many images at once, with repeatability (mean, SD, 3σ) per folder.
- Acceptance script `tests/benchmarks/sem_metrology_eval.py`.

## Unreleased — SEM M3: image processing

- Line levelling, Fourier destriping, background levelling, scan-line alignment, denoising, contrast/CLAHE and sharpening; the chain is kept in the measurement record.
- Saturated areas are marked (never repaired) and left out of the magic wand and line profiles.
- Before/after view, multi-frame alignment and averaging, processed-image export with the source calibration.
- `vexel sem process` and `vexel sem average`; acceptance script `tests/benchmarks/sem_processing_eval.py`.

## 未发布

- **SEM 手动测量**（SEM 计划 M2）：长度、折线、面积（多边形、自由画、魔棒）、角度、分类计数、圆与椭圆拟合、线剖面（阈值、最大梯度、亮边峰值三种边缘定义；线宽、间隔、按自相关与按边缘的周期）；倾斜校正（1/cos θ）；拖动修改、撤销与重做；测量按图像 SHA-256 自动保存并在重新打开时恢复；导出 Excel、CSV、带标注与比例尺的 PNG/SVG、可复现的测量记录。`vexel sem measure`、`vexel sem profile`。合成几何验收：误差均不超过 1 像素对应量，线宽 ≤ 0.5 像素、周期 ≤ 0.2 像素。新增依赖 openpyxl（Excel 导出）。
- **SEM 读取与标定**（SEM 计划 M1）：读取 Thermo Fisher（FEI）、Zeiss、TESCAN、Hitachi、JEOL 的仪器元数据（像素尺寸、成像区高度、电压、放大倍数、视场宽度、工作距离、倾角）；自动识别并裁掉信息栏；测量比例尺（端点刻度、圆头、虚线刻度三种画法）并用文字识别读出标注；与视场宽度或元数据交叉核对；手动标定（点比例尺两端或输入像素尺寸）；经人确认的标定按文件 SHA-256 记录。`vexel sem calibrate`、`vexel sem info`；SEM 窗口显示信息栏、比例尺、来源、核对与确认。在真实的 FEI 与 Zeiss 文件上，信息栏识别与元数据相差 0.18%–0.98%。
- 文字识别为可选组件 `vexel[sem]`（RapidOCR、ONNX Runtime，本机运行、不联网，在独立进程中运行以免与视频库冲突）；离线安装包已包含。
- 合成 SEM 图像生成器（五种厂商布局、带精确真值）与标定验收脚本 `tests/benchmarks/sem_calibration_eval.py`（可直接对真实数据文件夹运行）。
- **模块化平台**（SEM 计划 M0）：微流控液滴与 SEM 作为独立模块运行；`vexel gui` 先显示模块启动器，按文件类型自动进入对应模块；每个窗口有“模块”菜单；`vexel gui --module`、`vexel modules`。SEM 模块为“开发中”（`VEXEL_PREVIEW=1` 可打开预览：识别 Thermo Fisher、Zeiss、TESCAN、Hitachi/JEOL 的元数据）。液滴模块行为不变。设计见 docs/modules.md。
- **组织策略**：管理员可用系统位置的 `policy.json` 锁定离线运行（只允许列出的内部服务）、禁止发送图像；`vexel policy`；规划模型设置窗口与诊断包显示策略。
- **离线安装包**：`scripts/build_offline_bundle.py` 生成含 uv、Python 与全部依赖的安装包，用于无法联网的计算机；在 macOS 上实测离线安装与分析，CI 每周在 Windows、Linux 上实测。
- 跨平台持续集成：Linux、Windows 每次提交运行全部测试，macOS 与回归基准每周；每次都构建 wheel 并按测试者的方式安装试运行（`.github/workflows/ci.yml`）。
- `scripts/build_dist.sh`：生成 wheel、由 `uv.lock` 导出的依赖版本约束文件和 SHA-256 校验值；测试者用 `uv tool install <wheel> -c <constraints>` 安装到与测试相同的版本。
- 内测说明分海外与中国大陆两套安装方式（大陆使用 USTC 与清华镜像）。
- 命令行在无法显示某些字符的终端（如 GBK 编码的 Windows 控制台）上不再因输出而中断。
- 批量报告：大数值坐标轴标注不再被截断。
- 界面截图（docs/screenshots）、下阶段开发任务评估、路线图 0.0.4。

## 0.6.0b1（内测版，2026-11）

第六阶段：批处理与实验级统计。

- `vexel batch init` / `vexel batch run` 与桌面界面的“批量分析（多个文件、分组统计）…”：一个配方分析设计表里的每个录像；单个文件出错只记录不中断；中途停止后再运行同一命令从停下处继续。
- 设计表：文件、组、重复、单文件标定与设置、任意元数据列；可从文件夹自动起草（子文件夹名作组与重复）；Excel 存的 UTF-8 / GBK CSV 都能读。
- 分组统计以重复为单位（同组同一重复的文件先平均）：描述统计与 95% 置信区间；两组 Welch t、均值差 CI、Hedges' g、Mann–Whitney U；多组 Welch ANOVA、Kruskal–Wallis、η²、两两 Welch t 加 Holm 校正；设计薄弱时给出提示。
- 批量报告（分组图、表、文件列表、方法、溯源）、`results.csv` / `replicates.csv` / `groups.csv` / `comparisons.csv`。
- `reproduce.py`：在新进程中重跑全部文件、重算统计，并逐个核对结果摘要。
- 英文方法段落：单次报告与批量报告都附英文 Methods，另存 `methods_en.txt`。
- 包裹计数：平滑后合并成一个峰的相邻细胞按斑点大小拆分（默认开启），WSCNet 真实数据上 92% → 96%；可选的小杂质过滤 `inclusions.min_size_fraction`。
- 液滴不动（抽帧、停流、静态阵列）时，探针按尺寸扫描找出液滴、规划器自动设置识别范围并关闭运动门控；`seg.motion_threshold=0` 表示不用运动门控。
- 液滴内计数评估（WSCNet 与 Droplet-Bead 两套真实数据）与“是否需要小模型”的决定条件：docs/eval_cell_counting.md。
- 模型插件接口：入口点 `vexel.plugins`、模型卡（版本、权重 SHA-256、许可证、训练数据、能否商用）、任务约定、溯源记录；`vexel plugins` 命令。见 docs/plugin_interface.md。

## 0.5.0b1（内测版，2026-11）

第一个对外的内测版本，覆盖路线图第一至第五阶段。详见 [用户手册](docs/user_manual.md) 与 [内测说明](docs/closed_testing/README.md)。

**分析（液滴包 S1）**
- 粒径均值、标准差、CV；按流道高度换算压扁液滴的体积。
- 追踪加虚拟计数线，跨帧去重计数；生成频率、间距、速度。
- 包裹计数、空/单/多包裹比例、泊松拟合与 λ 置信区间。
- 单色荧光：每滴荧光强度、自动阴阳判读、阳性比例、每滴拷贝数。
- 质控规则、可疑液滴列表、叠加复核图、单文件 HTML 报告、完整溯源记录。

**流式**
- `vexel replay`、`vexel watch`、`vexel live`：回放或边采集边分析，滚动统计、超限与漂移报警，增量写入 OME-Zarr，采集结束后自动全量终算。

**界面与人工纠错**
- 桌面界面与首次使用引导；画笔训练像素分类器；复核与纠错窗口（轮廓、细胞数、阴阳性、排除），按修改重算。

**智能体**
- `vexel probe`：数据指纹与四宫格诊断图。
- `vexel plan` 与界面里的“自动规划…”：按数据和一句话目标起草配方，在前几百帧试跑并调整，交给你确认。
- 配方记忆：记住在相似数据上通过质控的设置。
- 规划模型可选：Claude、DeepSeek、通义千问、Gemini、任何 OpenAI 兼容服务、本地 Ollama，或完全离线的规则引擎；不可用时自动降级。密钥只从环境变量读取，默认只发数字不发图像。
- `vexel mcp`：MCP 服务，供 AI 助手调用。

**内测支持**
- `vexel bugreport` 与 帮助 → 导出诊断包…：版本、设置、配方、汇总，不含图像和密钥。
- 微流控开发进度评估、内测说明、反馈表、已知问题、组织清单。

已知问题见 [docs/closed_testing/known_issues.md](docs/closed_testing/known_issues.md)。
