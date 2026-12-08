# Changelog

All notable changes to **Vexel Scientific Image Analysis Workbench** (Web Workbench + Unified Desktop Shell + Python Phase 2 Deep Engine) are documented here.

---

## [0.9.2-dev] — 2026-12-07

### P0–P2 Stabilization, Cloud Safety & Licensing Hardening
- **Review Window Thread Safety (D3)** (`vexel/src/vexel/ui/review.py`, in eeb458a):
  - Replaced cross-thread lambda progress handler with a main-thread `ReviewWindow._on_progress` bound slot so Qt guarantees queued GUI updates during background re-runs.
- **Modal resources and price** (`vexel/deploy/train/modal_app.py`, `vexel/src/vexel/train/backends.py`):
  - The training function asks for 8 CPU cores and 16 GiB (`VEXEL_MODAL_CPU`, `VEXEL_MODAL_MEMORY_MB`); the price estimate counts GPU + CPU + RAM (L4 about $1.31/h instead of $0.80/h).
- **AutoDL 50 GB Fixed Disk Budget Guard (D5 Prep)** (`vexel/src/vexel/train/backends.py`):
  - Added `estimate_disk_gb` and `DISK_LIMIT_GB` (`50 GB` with `5 GB` reserve) so `plan()` rejects oversized synthetic datasets with `LimitExceeded` before provisioning remote AutoDL containers.
- **Commercial-Safe Fluorescence Default Priority** (`vexel/src/vexel/packs/fluo/segment.py`, `models.py`):
  - Prioritized Apache-2.0 **InstanSeg** and BSD-3 **StarDist** ahead of opt-in non-commercial **CellSAM** in `method="auto"` mode while keeping explicit CellSAM opt-in intact.
- **Web Hardening Verified (E1–E3)**:
  - Confirmed `isAllowedEngineUrl` SSRF protection, honest `missing` status on weightless built-in model cards, and unified `package.json` scripts (`69/69` tests and `tsc --noEmit` passing).

### Fixes after review (2026-12-08)
- `vexel/uv.lock` again includes `modal` (the `cloud` extra): without it `uv sync --locked` and the Modal image build failed.
- Web training dispatch: the "vexel-train-job/1" descriptor sent by `server.ts` was not a valid job for the desktop training server (unknown keys, no data) and was removed; the Web LoRA job goes to `VEXEL_GPU_TRAIN_ENDPOINT` as before.
- `nested` measures noise from every row again (same values as before, one buffer); `appearance` accepts small colour images.
- English strings for the new fill-opacity controls and the fluorescence "auto" method; tests updated for the `/api/v1` gateway aliases and the pseudocolour default.

### Segmentation Visualization Upgrade (Web & Qt Desktop)
- **High-Contrast Prominent ROI Boundaries** (`src/components/ScientificCanvas.tsx`, `src/components/canvas/canvasOverlays.ts`, `vexel/src/vexel/ui/sem_canvas.py`):
  - Upgraded analysis ROI and training ROI overlays with dual-stroke dark-halo + bright vivid dashed borders, solid corner handle squares + bold L-brackets, exterior dimming scrim, and crisp dimension badges readable over both dark SEM and bright TEM backgrounds.
- **60% Default Neighbor-Distinct Particle Mask Fill + Crisp Outlines** (`src/engine/instanceColors.ts`, `src/components/ScientificCanvas.tsx`, `vexel/src/vexel/ui/sem_canvas.py`, `vexel/src/vexel/ui/fluo_canvas.py`, `vexel/src/vexel/ui/preferences.py`):
  - Raised default segmentation mask fill opacity to **60%** (`MASK_FILL_ALPHA = 0.60`, live-adjustable in the Web canvas overlay panel) with dark-haloed sharp outlines and spatial neighbor graph coloring so adjacent/touching particles never share the same fill color across both Web and Qt Desktop canvases.

---

## [0.9.1-dev] — 2026-12-02

### Encapsulin Concentric-Ring Detector & Cross-Image Auto-Adaptive Workflows
- **Concentric-Ring Encapsulin Nanocage Operator (`sem.encapsulin` & `encapsulin_nanocages`)** (`src/engine/encapsulin.ts`, `src/engine/operators.ts`, `src/engine/recipeCatalog.ts`):
  - Built dedicated multi-scale radial ring-shell matcher targeting the authentic TEM/Cryo-EM Encapsulin concentric profile: **outermost dark shadow halo → bright circular protein shell membrane → light interior cavity with dark encapsulated cargo granules**, with 36-ray sub-pixel contour snapping and automatic cargo granule counting (`cargo_loaded_pct`, `avg_cargo_count`).
  - Eliminated over-filtering on real micrographs via unbiased radial band averaging (`[0.78R..0.86R]` vs `[1.04R..1.13R]`), wider default diameter coverage (`12–180 px`, slider up to `360 px`), relaxed circularity (`0.60`), border-cage retention by default, 3/4-quadrant support for touching hollow rings (while requiring 4-quadrant closure on non-hollow blobs to reject rod/streak endcaps), outlier-resistant `p98–p02` dynamic span, and post-NMS top-candidate relative gating so a single bright dust speck or regional stain gradient never suppresses fainter Encapsulins.
- **Cross-Image Auto-Adaptive Workflow Parameters** (`src/engine/adaptiveWorkflow.ts`, `src/types/vexel.ts`, `src/components/inspector/SegmentStepPanel.tsx`, `src/App.tsx`):
  - Saving a workflow captures a compact `referenceProfile` (brightness, noise σ, dynamic range, background shading, low-contrast score) and enables `autoAdaptParams` by default.
  - When applied to new single images or batch queues, workflow steps and ordering remain **100% invariant** while per-step parameters (`sem.denoise`, `sem.background`, `sem.multiscale_fusion`, `sem.particles`, `sem.encapsulin`, `cell.segment`, `droplet.segment`, `sem.lines`) automatically adapt to each image's illumination, contrast, and noise level, with a compact toggle and per-parameter adaptation log in Step 04.

### Segmentation Visualization, Recipe Picker & Manual Drawing UX
- **Persistent Recipe Picker** (`src/components/inspector/SegmentStepPanel.tsx`):
  - Removed auto-collapse after selecting a recipe so users can rapidly compare recipes side-by-side without reopening the list.
- **High-Visibility Neighbor-Distinct Instance Masks** (`src/engine/instanceColors.ts`, `src/components/ScientificCanvas.tsx`):
  - Increased semi-transparent mask fill opacity (`MASK_FILL_ALPHA = 0.46`) and added spatial-adjacency greedy graph coloring (`assignNeighborDistinctColors`) using a 12-color perceptual palette so touching particles always render in distinct colors.
- **Opt-In Classification & QC Display** (`src/App.tsx`, `src/components/ScientificCanvas.tsx`, `src/components/inspector/SegmentStepPanel.tsx`, `src/components/inspector/ReportStepPanel.tsx`):
  - Disabled classification and Pass/Fail QC overlays/badges by default (`classificationEnabled = false`); when explicitly enabled by the user, masks, labels, and report cards switch seamlessly to class-based coloring and QC diagnostics.
- **`Esc` Key Exit for Manual Drawing** (`src/components/ScientificCanvas.tsx`, `src/App.tsx`):
  - Pressing `Esc` during brush/polygon/SAM/ROI drawing cancels any in-progress stroke and immediately returns to `pan` navigation mode.

---

## [0.9.0-dev] — 2026-12-01

### Calibration, Workflow Isolation & Recipe Discovery UX
- **Dual-Endpoint Scale Bar Magnetic Snapping** (`src/engine/samples.ts`, `src/components/ScientificCanvas.tsx`):
  - Added `snapSinglePointToScaleBarEdge` to magnetically detect and lock onto high-contrast scale-bar tips on hover *before* mouse-down, displaying a live emerald start-edge crosshair and lock badge (`起点已吸附`).
  - Enhanced `snapManualLineToScaleBar` with symmetric dual-endpoint sub-pixel refinement and independent endpoint fallback for ticked, interrupted, or low-contrast bars; live canvas badges now clearly distinguish `起点已吸附` / `终点已吸附` / `双端已吸附` (hold `Alt` for freehand).
  - Guaranteed confirmed scale bars remain anchored strictly to the **bottom-right corner** of the canvas via `drawAnchoredScaleBar` (`src/components/canvas/canvasOverlays.ts`).
- **Preprocess & Measure Isolation from Downstream Segmentation** (`src/engine/operators.ts`, `src/App.tsx`, `src/components/inspector/PreprocessStepPanel.tsx`):
  - Added `executePreprocessOnly` (`preprocessOnly: true` option in `executeRecipe`) so toggling or tuning preprocessing operators in Step 02 updates the canvas image (`processedGray`) live **without** triggering downstream segmentation operators, loading AI models, or rendering segmentation overlays.
  - Added per-specimen `segmentationActivatedBySpecimen` state: initial load, file import, and specimen switching stage cleanly without auto-running segmentation (unless user explicitly opts into full-auto import). If a user activates/runs a recipe in Step 04 and later returns to Step 02 to adjust preprocessing, changes automatically re-evaluate the active recipe.
  - Suppressed segmentation boundary overlays in Step 01 (`import`), Step 03 (`measure`), and unactivated Step 02 (`preprocess`) so calibration and manual measurement remain uncluttered.
  - Fixed `sem.flatten_bg` ↔ `sem.background` catalog alias mapping in `PreprocessStepPanel` and `executeRecipe` so all 4 core preprocessing toggles (`sem.destripe`, `sem.background`, `sem.denoise`, `sem.multiscale_fusion`) render and execute consistently.
- **Categorized, Icon-Guided Recipe Picker** (`src/engine/recipeCatalog.ts`, `src/components/inspector/SegmentStepPanel.tsx`):
  - Replaced the flat 13-item `<select>` dropdown with an expandable categorized recipe selector featuring 6 domain categories (`我的配方`, `颗粒与微粒`, `多层与纤维`, `半导体与电路`, `细胞与液滴`, `通用与手工`), interactive category filter buttons, semantic morphology icons, concise titles, and one-line scope hints.

### Phase 2 — Python Local/Remote U-Net + LoRA + ONNX Deep Learning Engine
- **New `vexel.dl` Python Package** (`vexel/src/vexel/dl/`):
  - `roi_dataset.py`: Multi-ROI annotation rasterizer producing 3-class boundary-aware targets (`0=background`, `1=interior`, `2=2px boundary`), signed distance weighting, spatial hold-out split, and deterministic microscopy augmentations (D4 dihedral flips/rotations, brightness/contrast jitter, Poisson-Gaussian noise).
  - `unet_lora.py`: 3 pluggable segmentation backbones (`unet_xs` ~120K params for fast CPU training; `unet_resnet18` and `unet_convnext_tiny` with frozen encoder + injectable `LoRALinear` / `LoRAConv2d` adapters), automatic CUDA / Apple MPS / CPU device selection, and Focal + Dice + Lovász-Softmax composite loss.
  - `roi_trainer.py`: Background async training job manager with cancellation, epoch progress streaming, and automatic evaluation (pixel mIoU, boundary F1, watershed instance F1@0.5).
  - `onnx_export.py`: Opset 17 dynamic-shape `.onnx` exporter with SHA-256 verification and `vexel.onnx.v1` metadata manifest for zero-dependency browser inference.
  - `benchmark.py`: Remote GPU/CPU benchmark CLI (`python -m vexel.dl.benchmark`) outputting JSON and Markdown tables across architectures and LoRA modes (`--quick` and full sweep).
- **FastAPI Deep Learning Routes & Frontend Bridge** (`vexel/src/vexel/serve.py`, `src/engine/pythonBridge.ts`, `src/components/inspector/SegmentStepPanel.tsx`):
  - Added `GET /api/v1/dl/capabilities`, `POST /api/v1/dl/train`, `GET /api/v1/dl/jobs/{id}`, `POST /api/v1/dl/jobs/{id}/cancel`, and `GET /api/v1/dl/jobs/{id}/onnx`.
  - Added Web MLP vs. Python U-Net engine switcher in Step 04 Manual Refine, automatic `.onnx` download into browser IndexedDB (`modelStore`), and immediate offline tiled `onnxruntime-web` inference across the full image.

### Phase 1 — QuPath/Napari 5-Step Workflow Overhaul & Incremental Multi-ROI Refinement
- **Unified 5-Step Workflow & Strict 1-to-1 Step Panels** (`src/components/InspectorPanel.tsx`, `src/components/inspector/*StepPanel.tsx`, `src/components/WorkflowStepperBar.tsx`):
  - Decomposed monolithic `InspectorPanel` (< 350 LOC) into dedicated step panels: `ImportStepPanel`, `PreprocessStepPanel`, `MeasureStepPanel`, `SegmentStepPanel`, and `ReportStepPanel`.
  - Eliminated duplicate UI controls across TopBar, StepperBar, Canvas, and Inspector; unified Napari Display popover (`contrast`, `brightness`, LUT, overlay styles, `occludedDisplayMode`).
  - Added **Expert Mode** toggle to hide low-level algorithm sliders by default for non-expert users while preserving full manual control when enabled.
  - Replaced verbose inline explanations with on-demand `InfoPopover` (`i`) icons.
  - Converted AI Assistant bar to an on-demand `Ctrl+K` floating palette (`AgentCommandBar`).
- **Incremental Multi-ROI Manual Refinement (Browser Phase 1)** (`src/engine/roiTraining.ts`, `src/engine/deepFewShotCore.ts`):
  - Auto-imports existing segmentation contours inside newly drawn Training ROIs so users only delete false positives or add missing particles via SAM click or Brush (with closed-loop auto-fill).
  - Upgraded browser few-shot DL to 3-class boundary-aware training (`interior` / `background` / `boundary`) cropped tightly to Training ROI bounds (5–20× faster feature extraction) and direct recipe upgrade (`更新当前配方` / `另存为新配方`).
- **BatchCenter Real-Time D3 Progress Bar & Flow Control** (`src/components/BatchCenter.tsx`):
  - Added D3-powered segmented progress bar displaying succeeded, failed, active, and pending specimens in real time, with Pause, Resume, and Stop controls mid-execution.
- **Desktop & Packaging Cleanup**:
  - Removed non-essential WebGL2 2.5D surface reconstruction (`Virtual3DPreviewWidget.tsx`, `surface25d` mode) to focus `Studio3DView` on true 3D Z-Stack volumetric analysis.
  - Switched `vexel gui` default to unified `vexel desktop`, deprecated legacy Qt window behind `--legacy-qt`, synced `vexel/scripts/build_dist.sh` frontend build, and removed stale `vexel/web/`.

---

## [0.8.0] — 2026-11-26

- Completed Web Workbench Phase 1–4 & Sprint C P0/P1/P2 closure:
  - 24-channel multi-scale feature pyramid + residual MLP few-shot Web Worker trainer + IndexedDB model store (`vexel_model_registry_v1`).
  - Offline `onnxruntime-web` tiled WASM inference (50 MB gate, SHA-256 verification, cosine-feathered tiling).
  - True 3D Z-Stack WebGL2 ray-marching & Web Worker volumetric analysis (26-connected components, Crofton surface area, Jacobi PCA axes, 3D N/C volume ratio).
  - Multi-page OME-TIFF / Gatan DM3-DM4 pure-TS decoder and OME-Zarr v0.4/v3 multiscale pyramid bridge.
  - Express security guardrails (`securityGuardrails.ts`, `imageSanitizer.ts`, SQLite RBAC/budget governance store) and Modal/RunPod GPU LoRA worker deployment kit (`deploy/gpu-worker/`).
