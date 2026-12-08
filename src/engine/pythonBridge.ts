import type {
  AnnotationStroke,
  DetectionObject,
  Lang,
  OverlayShape,
  RoiRect,
  RunResult,
  Specimen,
  SummaryMetric,
  TrainingRoiBox,
  UnifiedRecipe,
} from '../types/vexel';

export interface DesktopEnvInfo {
  isDesktopShell: boolean;
  defaultEngineMode: 'web' | 'python';
  defaultPythonUrl: string;
}

export interface PythonHealthResponse {
  status: string;
  engine: string;
  version?: string;
  ui_served?: boolean;
  capabilities?: string[];
  readers?: string[];
}

export interface PythonProcessingStep {
  op: string;
  params: Record<string, number | boolean | string>;
  enabled: boolean;
}

/**
 * Inspect URL query parameters set by `vexel desktop` (`?engine=python&desktop=1&pythonUrl=...`)
 * so the unified Web UI automatically binds to the local Python engine on startup.
 */
export function detectDesktopPythonEnv(): DesktopEnvInfo {
  if (typeof window === 'undefined') {
    return { isDesktopShell: false, defaultEngineMode: 'web', defaultPythonUrl: 'http://127.0.0.1:8765' };
  }
  const params = new URLSearchParams(window.location.search);
  const desktop = params.get('desktop') === '1';
  const engineParam = params.get('engine');
  const urlParam = params.get('pythonUrl');
  const safeUrl =
    urlParam && /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(urlParam.trim())
      ? urlParam.trim().replace(/\/+$/, '')
      : desktop
      ? window.location.origin
      : 'http://127.0.0.1:8765';
  return {
    isDesktopShell: desktop,
    defaultEngineMode: desktop || engineParam === 'python' ? 'python' : 'web',
    defaultPythonUrl: safeUrl,
  };
}

function isSameOriginOrLoopback(baseUrl: string): boolean {
  if (typeof window === 'undefined') return false;
  const clean = baseUrl.trim().replace(/\/+$/, '');
  if (!clean || clean === window.location.origin) return true;
  return /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i.test(clean);
}

/** Check connectivity to the local Python `vexel serve` / `vexel desktop` engine. */
export async function checkPythonEngine(
  baseUrl: string
): Promise<{ ok: boolean; data?: PythonHealthResponse; error?: string }> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  if (!clean) return { ok: false, error: 'Missing Python engine URL' };

  // Prefer direct browser fetch when same-origin or loopback localhost
  if (isSameOriginOrLoopback(clean)) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 2800);
      const res = await fetch(`${clean}/api/v1/health`, { signal: controller.signal });
      clearTimeout(timer);
      if (res.ok) {
        const data = (await res.json()) as PythonHealthResponse;
        if (data?.engine === 'vexel-python') {
          return { ok: true, data };
        }
      }
    } catch {
      // Fall through to Node proxy check below when hosted via Vite server.ts
    }
  }

  try {
    const res = await fetch('/api/v1/python-bridge/check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ baseUrl: clean }),
    });
    const data = (await res.json()) as { ok?: boolean; data?: PythonHealthResponse; error?: string };
    if (res.ok && data.ok) {
      return { ok: true, data: data.data };
    }
    return { ok: false, error: data.error || `HTTP ${res.status}` };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

function float32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    const slice = bytes.subarray(i, Math.min(i + chunk, bytes.length));
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

/**
 * Translate a Web UnifiedRecipe into the matching Python `vexel.packs.sem` recipe name,
 * recipe params, and preprocessing steps (including `multiscale_fusion`).
 */
export function mapRecipeToPythonSem(recipe: UnifiedRecipe): {
  semRecipe: string;
  params: Record<string, number | boolean | string>;
  processingSteps: PythonProcessingStep[];
} {
  const processingSteps: PythonProcessingStep[] = [];
  let semRecipe = 'particles';
  const params: Record<string, number | boolean | string> = {};

  for (const step of recipe.steps) {
    if (!step.enabled) continue;
    switch (step.op) {
      case 'sem.destripe':
        processingSteps.push({
          op: 'destripe',
          enabled: true,
          params: {
            direction: String(step.params.direction ?? 'horizontal'),
            strength: Number(step.params.strength ?? 0.5),
          },
        });
        break;
      case 'sem.flatten_bg':
      case 'preprocess.background':
        processingSteps.push({
          op: 'background',
          enabled: true,
          params: {
            radius: Math.max(15, Number(step.params.radius ?? step.params.sigma ?? 40)),
          },
        });
        break;
      case 'sem.denoise':
      case 'preprocess.denoise':
        processingSteps.push({
          op: 'denoise',
          enabled: true,
          params: {
            method: String(step.params.method ?? 'gaussian'),
            strength: Number(step.params.sigma ?? step.params.strength ?? 1.2),
          },
        });
        break;
      case 'sem.multiscale_fusion':
      case 'preprocess.multiscale_fusion':
        processingSteps.push({
          op: 'multiscale_fusion',
          enabled: true,
          params: {
            blend: Number(step.params.fusionStrength ?? step.params.strength ?? step.params.blend ?? 0.65),
            denoise: Number(step.params.denoiseSigma ?? step.params.denoise ?? 0.8),
          },
        });
        break;
      case 'sem.particles':
        semRecipe = 'particles';
        if (step.params.polarity) params.polarity = String(step.params.polarity);
        if (step.params.minAreaPx !== undefined) {
          params.min_diameter = Math.max(3, Math.round(Math.sqrt(Number(step.params.minAreaPx) * 4 / Math.PI)));
        }
        if (step.params.thresholdOffset !== undefined) {
          params.offset = Number(step.params.thresholdOffset);
        }
        break;
      case 'sem.pores':
        semRecipe = 'pores';
        break;
      case 'sem.holes':
        semRecipe = 'holes';
        break;
      case 'sem.lines':
        semRecipe = 'lines';
        break;
      case 'sem.fibres':
        semRecipe = 'fibres';
        break;
      case 'sem.layers':
      case 'sem.multilayer':
        semRecipe = 'layers';
        break;
      default:
        break;
    }
  }

  return { semRecipe, params, processingSteps };
}

interface PythonSemMeasureResponse {
  engine: string;
  version: string;
  recipe: string;
  recipe_label: string;
  unit: string;
  summary: Array<{ key: string; label: string; value: number | string | null; unit: string; kind: string }>;
  objects: Array<Record<string, unknown>>;
  shapes: Array<{
    kind: string;
    points: unknown;
    color: string;
    anchor?: [number, number];
    label?: string;
  }>;
  warnings: string[];
  error: string | null;
  processing_steps?: string[];
  image: { width: number; height: number; sha256: string };
}

/**
 * Execute SEM preprocessing + segmentation on the local Python engine (`POST /api/v1/sem/measure`)
 * and map the validated Python result into the unified Web `RunResult`.
 */
export async function runPythonSemMeasure(
  baseUrl: string,
  specimen: Specimen,
  recipe: UnifiedRecipe,
  lang: Lang,
  roi?: RoiRect | null
): Promise<RunResult> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const t0 = performance.now();
  const { semRecipe, params, processingSteps } = mapRecipeToPythonSem(recipe);

  const payload: Record<string, unknown> = {
    recipe: semRecipe,
    params,
    processing_steps: processingSteps,
    pixels: float32ToBase64(specimen.gray),
    width: specimen.width,
    height: specimen.height,
    pixel_size: specimen.calibration.confirmed ? specimen.calibration.pixelSize : null,
    unit: specimen.calibration.spaceUnit,
    crop_rows: specimen.calibration.cropRows ?? null,
    lang,
  };
  if (roi && roi.width > 4 && roi.height > 4) {
    payload.region = [roi.x, roi.y, roi.x + roi.width, roi.y + roi.height];
  }

  const res = await fetch(`${clean}/api/v1/sem/measure`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Python engine HTTP ${res.status}: ${text.slice(0, 200)}`);
  }
  const data = (await res.json()) as PythonSemMeasureResponse;
  if (data.error) {
    throw new Error(data.error);
  }

  const objects: DetectionObject[] = (data.objects ?? []).map((row, idx) => {
    const id = idx + 1;
    const x = Number(row.x_px ?? row.cx ?? row.x ?? 0);
    const y = Number(row.y_px ?? row.cy ?? row.y ?? 0);
    const diameter =
      row.diameter !== undefined
        ? Number(row.diameter)
        : row.equiv_diameter !== undefined
        ? Number(row.equiv_diameter)
        : undefined;
    const area = row.area !== undefined ? Number(row.area) : undefined;
    const circularity = row.circularity !== undefined ? Number(row.circularity) : undefined;
    const kindMap: Record<string, DetectionObject['kind']> = {
      particles: 'particle',
      pores: 'pore',
      holes: 'hole',
      lines: 'line',
      fibres: 'fibre',
      layers: 'layer',
    };
    return {
      id,
      kind: kindMap[data.recipe] ?? 'particle',
      x: Number.isFinite(x) ? x : 0,
      y: Number.isFinite(y) ? y : 0,
      diameter: diameter !== undefined && Number.isFinite(diameter) ? diameter : undefined,
      area: area !== undefined && Number.isFinite(area) ? area : undefined,
      circularity: circularity !== undefined && Number.isFinite(circularity) ? circularity : undefined,
      confidence: 0.92,
      cls: 'normal',
    };
  });

  const shapes: OverlayShape[] = [];
  (data.shapes ?? []).forEach((s, idx) => {
    const oid = idx < objects.length ? objects[idx].id : undefined;
    if (s.kind === 'polygon' && Array.isArray(s.points)) {
      const pts = (s.points as Array<[number, number]>).filter(
        (p) => Array.isArray(p) && p.length >= 2
      );
      if (pts.length >= 3) {
        shapes.push({
          id: `py_poly_${idx}`,
          kind: 'polygon',
          points: pts,
          color: s.color || '#06B6D4',
          fill: 'rgba(6, 182, 212, 0.16)',
          label: s.label,
          objectId: oid,
          layer: 'segmentation',
        });
      }
    } else if (s.kind === 'polyline' && Array.isArray(s.points)) {
      const pts = (s.points as Array<[number, number]>).filter(
        (p) => Array.isArray(p) && p.length >= 2
      );
      if (pts.length >= 2) {
        shapes.push({
          id: `py_line_${idx}`,
          kind: 'polyline',
          points: pts,
          color: s.color || '#F59E0B',
          label: s.label,
          objectId: oid,
          layer: 'edges',
        });
      }
    } else if (s.kind === 'ellipse' && Array.isArray(s.points) && s.points.length >= 4) {
      const [cx, cy, a, b] = s.points as number[];
      shapes.push({
        id: `py_ell_${idx}`,
        kind: 'circle',
        points: [
          [cx, cy],
          [Math.max(1, a), Math.max(1, b)],
        ],
        color: s.color || '#06B6D4',
        fill: 'rgba(6, 182, 212, 0.14)',
        label: s.label,
        objectId: oid,
        layer: 'segmentation',
      });
    }
  });

  const summary: SummaryMetric[] = (data.summary ?? []).map((m, idx) => ({
    key: m.key,
    labelZh: m.label,
    labelEn: m.label,
    value: m.value,
    unit: m.unit || '',
    highlight: idx < 3,
  }));

  const summaryMap: Record<string, number | string | null> = {};
  for (const m of summary) {
    summaryMap[m.key] = m.value;
  }

  const elapsed = Math.max(1, Math.round(performance.now() - t0));
  const resultDigest = `py:${data.image.sha256.slice(0, 12)}`;
  const recipeSnapshot: UnifiedRecipe = JSON.parse(JSON.stringify(recipe));
  const qcSummary =
    data.processing_steps && data.processing_steps.length > 0
      ? data.processing_steps.join(' + ')
      : `vexel-python ${data.version}`;

  return {
    recipe: recipeSnapshot,
    recipeDigest: recipe.id,
    resultDigest,
    executedAt: new Date().toISOString(),
    durationMs: elapsed,
    status: (data.warnings?.length ?? 0) > 0 ? 'warning' : 'completed',
    summary,
    summaryMap,
    objects,
    shapes,
    stepPreviews: [
      {
        stepId: 'python_engine_step',
        op: `python.sem.${data.recipe}`,
        labelZh: `Python · ${data.recipe_label}`,
        labelEn: `Python · ${data.recipe_label}`,
        durationMs: elapsed,
        qcSummary,
      },
    ],
    warnings: data.warnings ?? [],
    roi: roi ?? null,
    provenance: {
      engine: `vexel-python (${clean})`,
      engineVersion: data.version || '0.3.0',
      inputName: specimen.name,
      inputSha256: data.image.sha256,
      recipeId: recipe.id,
      recipeDigest: recipe.id,
      resultDigest,
      calibrated: specimen.calibration.confirmed,
      pixelSize: specimen.calibration.pixelSize,
      spaceUnit: specimen.calibration.spaceUnit,
      modelRefs: [],
      correctionsApplied: 0,
      steps: [
        {
          id: 'python_engine_step',
          op: `python.sem.${data.recipe}`,
          durationMs: elapsed,
          qc: qcSummary,
        },
      ],
    },
  };
}

// ============================================================================
// Phase 2 Deep Learning HTTP Bridge (`vexel.server.dl_api`)
// ============================================================================

export type PythonUnetArch = 'unet_xs' | 'unet_s' | 'unet_m';

export interface PythonDlEnvironmentInfo {
  device?: string;
  torch_available?: boolean;
  torch_version?: string | null;
  cuda_available?: boolean;
  mps_available?: boolean;
  gpu_name?: string | null;
  gpu_vram_gb?: number | null;
  onnxruntime_available?: boolean;
  onnxruntime_providers?: string[];
  [key: string]: unknown;
}

export interface PythonDlCapabilities {
  engine: string;
  version: string;
  phase: number;
  environment: PythonDlEnvironmentInfo;
  can_train_roi: boolean;
  can_infer_onnx: boolean;
  can_prompt_sam: boolean;
  active_train_job_id: string | null;
  installed_models: Array<{
    ref: string;
    id: string;
    version: string;
    heads: string[];
    sha256: string;
    description: string;
    has_checkpoint: boolean;
  }>;
  prompt_models: Array<{ ref: string; version: string; description: string }>;
  allowlist: {
    archs: PythonUnetArch[];
    lora_ranks: number[];
    devices: string[];
    epochs_range: [number, number];
    patch_sizes: number[];
    max_rois: number;
  };
}

export interface PythonRoiAnnotationPayload {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  polygons: Array<Array<[number, number]>>;
  note: string;
}

export interface PythonRoiTrainEpochPoint {
  epoch: number;
  total_epochs: number;
  train_loss: number;
  val_loss: number;
  val_f1: number;
  val_mean_iou: number;
  elapsed_sec: number;
  lr: number;
}

export interface PythonRoiTrainResultSummary {
  model_ref: string;
  device: string;
  arch: PythonUnetArch;
  parameters_m: number;
  trainable_parameters_m: number;
  epochs_run: number;
  best_epoch: number;
  best_val_loss: number;
  scores: {
    f1?: number;
    precision?: number;
    recall?: number;
    mean_iou?: number;
    merged?: number;
    split?: number;
    count_error?: number;
    diameter_error?: number;
  };
  elapsed_sec: number;
  peak_rss_mb: number;
  peak_vram_mb: number;
  onnx_bytes: number;
  onnx_sha256: string;
  stopped: string;
  registered: boolean;
  split_notes?: string[];
}

export interface PythonRoiTrainJob {
  job_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: number;
  config: {
    model_id: string;
    version: string;
    arch: PythonUnetArch;
    epochs: number;
    patch_size: number;
    freeze_encoder: boolean;
    lora_rank: number;
    roi_count: number;
    total_instances: number;
  };
  progress: Partial<PythonRoiTrainEpochPoint>;
  history: PythonRoiTrainEpochPoint[];
  result: PythonRoiTrainResultSummary | null;
  onnx_ready: boolean;
  onnx_sha256: string | null;
  onnx_download_url: string | null;
  error: string | null;
}

export interface PythonSamPredictResult {
  engine: string;
  model_ref: string;
  crop: [number, number, number, number];
  predicted_iou: number;
  area_px: number;
  polygons: Array<Array<[number, number]>>;
  latency_ms: number;
}

export interface PythonInstanceInferResult {
  engine: string;
  version: string;
  model_ref: string;
  sha256: string;
  image: { width: number; height: number; sha256: string };
  unit: string;
  summary: Array<{ key: string; label: string; value: number | string | null; unit: string; kind: string }>;
  objects: Array<{
    id: number;
    x_px: number;
    y_px: number;
    area_px: number;
    area: number;
    diameter: number;
    circularity: number;
    unit: string;
  }>;
  shapes: Array<{
    kind: string;
    points: Array<[number, number]>;
    color: string;
    anchor?: [number, number];
    label?: string;
    object_id?: number;
  }>;
  timing: {
    inference_ms: number;
    postprocess_ms: number;
    total_ms: number;
  };
}

function buildDlHeaders(apiToken?: string, includeJson = false): Record<string, string> {
  const headers: Record<string, string> = {};
  if (includeJson) headers['Content-Type'] = 'application/json';
  const trimmed = apiToken?.trim();
  if (trimmed) headers['Authorization'] = `Bearer ${trimmed}`;
  return headers;
}

/**
 * Convert frontend TrainingRoiBox[] + AnnotationStroke[] into the Python Phase 2
 * `/api/v1/dl/train/roi` payload (`RoiAnnotationPayload`: `{ id, x, y, width, height, polygons, note }`).
 * Excludes background strokes (`classId === 2`) and enforces `width/height >= 32`.
 */
export function buildRoiPolygonsPayload(
  rois: TrainingRoiBox[],
  strokes: AnnotationStroke[]
): PythonRoiAnnotationPayload[] {
  const fgStrokes = strokes.filter((s) => s.classId !== 2 && s.points.length >= 3);
  const items: PythonRoiAnnotationPayload[] = [];

  for (const r of rois) {
    const rw = Math.round(r.rect.width);
    const rh = Math.round(r.rect.height);
    if (rw < 32 || rh < 32) continue;
    const x0 = Math.max(0, Math.round(r.rect.x));
    const y0 = Math.max(0, Math.round(r.rect.y));
    const x1 = x0 + rw;
    const y1 = y0 + rh;
    const polygons: Array<Array<[number, number]>> = [];

    for (const s of fgStrokes) {
      let inside = false;
      for (const [px, py] of s.points) {
        if (px >= x0 && px <= x1 && py >= y0 && py <= y1) {
          inside = true;
          break;
        }
      }
      if (!inside) continue;
      const poly: Array<[number, number]> = s.points.map(([px, py]) => [
        Math.round(px * 100) / 100,
        Math.round(py * 100) / 100,
      ]);
      if (poly.length >= 3) {
        polygons.push(poly);
      }
    }

    items.push({
      id: (r.id || `roi_${items.length + 1}`).slice(0, 64),
      x: x0,
      y: y0,
      width: rw,
      height: rh,
      polygons,
      note: (r.label || '').slice(0, 160),
    });
  }

  return items;
}

/** Query Phase 2 DL hardware & model capabilities (`GET /api/v1/dl/capabilities`). */
export async function fetchPythonDlCapabilities(
  baseUrl: string,
  apiToken?: string
): Promise<{ ok: boolean; data?: PythonDlCapabilities; error?: string }> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  if (!clean) return { ok: false, error: 'Missing Python engine URL' };
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    const res = await fetch(`${clean}/api/v1/dl/capabilities`, {
      method: 'GET',
      headers: buildDlHeaders(apiToken, false),
      signal: controller.signal,
    });
    clearTimeout(timer);
    if (!res.ok) {
      const txt = await res.text();
      return { ok: false, error: `HTTP ${res.status}: ${txt.slice(0, 160)}` };
    }
    const data = (await res.json()) as PythonDlCapabilities;
    return { ok: true, data };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

/** Run real SAM 2.1 interactive click-to-outline on the Python DL engine (`POST /api/v1/dl/sam/predict`). */
export async function predictPythonSam(
  baseUrl: string,
  specimen: Specimen,
  prompts: Array<{ x: number; y: number; label: 0 | 1 }>,
  options: {
    workingGray?: Float32Array;
    view?: [number, number, number, number];
    threshold?: number;
    modelRef?: string | null;
    apiToken?: string;
  } = {}
): Promise<PythonSamPredictResult> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const pixels = options.workingGray ?? specimen.gray;
  const payload: Record<string, unknown> = {
    pixels: float32ToBase64(pixels),
    width: specimen.width,
    height: specimen.height,
    points: prompts.map((p) => [p.x, p.y]),
    labels: prompts.map((p) => p.label),
    threshold: options.threshold ?? 0.0,
  };
  if (options.view) payload.view = options.view;
  if (options.modelRef) payload.model_ref = options.modelRef;

  const res = await fetch(`${clean}/api/v1/dl/sam/predict`, {
    method: 'POST',
    headers: buildDlHeaders(options.apiToken, true),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python SAM HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as PythonSamPredictResult;
}

/** Submit an asynchronous Multi-ROI few-shot U-Net training job (`POST /api/v1/dl/train/roi`). */
export async function submitPythonRoiTrainJob(
  baseUrl: string,
  specimen: Specimen,
  rois: TrainingRoiBox[],
  strokes: AnnotationStroke[],
  options: {
    workingGray?: Float32Array;
    modelId?: string;
    version?: string;
    arch?: PythonUnetArch;
    epochs?: number;
    lr?: number;
    freezeEncoder?: boolean;
    loraRank?: number;
    baseModelRef?: string | null;
    registerModel?: boolean;
    apiToken?: string;
  } = {}
): Promise<PythonRoiTrainJob> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const roiAnnotations = buildRoiPolygonsPayload(rois, strokes);
  const annotatedRois = roiAnnotations.filter((r) => r.polygons.length > 0);
  if (annotatedRois.length === 0) {
    throw new Error('At least one ROI (>=32x32 px) with annotated particle polygons is required.');
  }

  const pixels = options.workingGray ?? specimen.gray;
  const payload = {
    pixels: float32ToBase64(pixels),
    width: specimen.width,
    height: specimen.height,
    crop_rows: specimen.calibration.cropRows ?? null,
    rois: roiAnnotations,
    model_id: options.modelId ?? 'sem-roi-unet',
    version: options.version ?? '1.0',
    arch: options.arch ?? 'unet_xs',
    epochs: options.epochs ?? 28,
    lr: options.lr ?? 2e-3,
    freeze_encoder: options.freezeEncoder ?? true,
    lora_rank: options.loraRank ?? 8,
    base_model_ref: options.baseModelRef ?? null,
    register_model: options.registerModel ?? true,
  };

  const res = await fetch(`${clean}/api/v1/dl/train/roi`, {
    method: 'POST',
    headers: buildDlHeaders(options.apiToken, true),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python train submit HTTP ${res.status}: ${txt.slice(0, 220)}`);
  }
  return (await res.json()) as PythonRoiTrainJob;
}

/** Poll status & epoch telemetry of a Python Multi-ROI training job (`GET /api/v1/dl/train/jobs/{jobId}`). */
export async function getPythonRoiTrainJob(
  baseUrl: string,
  jobId: string,
  apiToken?: string
): Promise<PythonRoiTrainJob> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const res = await fetch(`${clean}/api/v1/dl/train/jobs/${encodeURIComponent(jobId)}`, {
    method: 'GET',
    headers: buildDlHeaders(apiToken, false),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python job status HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as PythonRoiTrainJob;
}

/** Cooperatively cancel an in-flight Python training job (`POST /api/v1/dl/train/jobs/{jobId}/cancel`). */
export async function cancelPythonRoiTrainJob(
  baseUrl: string,
  jobId: string,
  apiToken?: string
): Promise<void> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  await fetch(`${clean}/api/v1/dl/train/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
    headers: buildDlHeaders(apiToken, false),
  });
}

/** Download the exported `.onnx` model binary produced by a completed Python training job. */
export async function downloadPythonTrainedOnnx(
  baseUrl: string,
  jobId: string,
  apiToken?: string
): Promise<{ bytes: ArrayBuffer; sha256Header: string | null }> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const res = await fetch(`${clean}/api/v1/dl/train/jobs/${encodeURIComponent(jobId)}/onnx`, {
    method: 'GET',
    headers: buildDlHeaders(apiToken, false),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python ONNX download HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  const sha256Header = res.headers.get('X-Vexel-Sha256');
  const bytes = await res.arrayBuffer();
  return { bytes, sha256Header };
}

/** Execute server-side tiled ONNX instance inference (`POST /api/v1/dl/infer/instances`). */
export async function runPythonInstanceInference(
  baseUrl: string,
  specimen: Specimen,
  modelRef: string,
  options: {
    workingGray?: Float32Array;
    tileSize?: number;
    overlap?: number;
    fgThreshold?: number;
    seedThreshold?: number;
    minArea?: number;
    apiToken?: string;
  } = {}
): Promise<PythonInstanceInferResult> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const pixels = options.workingGray ?? specimen.gray;
  const payload = {
    pixels: float32ToBase64(pixels),
    width: specimen.width,
    height: specimen.height,
    crop_rows: specimen.calibration.cropRows ?? null,
    pixel_size: specimen.calibration.confirmed ? specimen.calibration.pixelSize : null,
    unit: specimen.calibration.spaceUnit,
    model_ref: modelRef,
    tile_size: options.tileSize ?? 512,
    overlap: options.overlap ?? 48,
    fg_threshold: options.fgThreshold ?? 0.5,
    seed_threshold: options.seedThreshold ?? 0.55,
    min_area: options.minArea ?? 12,
  };
  const res = await fetch(`${clean}/api/v1/dl/infer/instances`, {
    method: 'POST',
    headers: buildDlHeaders(options.apiToken, true),
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python instance infer HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as PythonInstanceInferResult;
}

/**
 * Subscribe to real-time SSE training telemetry (`GET /api/v1/dl/train/jobs/{jobId}/events`),
 * gracefully falling back to polling if the server does not expose SSE.
 */
export async function streamPythonRoiTrainJob(
  baseUrl: string,
  jobId: string,
  onUpdate: (job: PythonRoiTrainJob) => void,
  options: { apiToken?: string; signal?: AbortSignal } = {}
): Promise<PythonRoiTrainJob> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const url = `${clean}/api/v1/dl/train/jobs/${encodeURIComponent(jobId)}/events`;
  try {
    const res = await fetch(url, {
      method: 'GET',
      headers: { ...buildDlHeaders(options.apiToken, false), Accept: 'text/event-stream' },
      signal: options.signal,
    });
    if (res.ok && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let lastJob: PythonRoiTrainJob | null = null;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const frames = buf.split('\n\n');
        buf = frames.pop() ?? '';
        for (const frame of frames) {
          const dataLine = frame
            .split('\n')
            .filter((l) => l.startsWith('data:'))
            .map((l) => l.slice(5).trim())
            .join('\n');
          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine) as PythonRoiTrainJob;
          lastJob = parsed;
          onUpdate(parsed);
          if (parsed.status === 'completed' || parsed.status === 'failed' || parsed.status === 'cancelled') {
            return parsed;
          }
        }
      }
      if (lastJob) return lastJob;
    }
  } catch (err) {
    if (options.signal?.aborted) throw err;
  }
  // Fallback to single status poll if SSE unavailable
  const fallback = await getPythonRoiTrainJob(clean, jobId, options.apiToken);
  onUpdate(fallback);
  return fallback;
}

export interface PythonCalibrateResult {
  engine: 'vexel-python';
  version: string;
  ok: boolean;
  confirmed: boolean;
  source: string;
  pixel_size_m: number | null;
  pixel_size: number | null;
  unit: string;
  crop_rows: number | null;
  label: string | null;
  text: string;
  warnings: string[];
}

/** Run Zeiss/FEI/TESCAN metadata & databar OCR calibration on the Python engine (`POST /api/v1/sem/calibrate`). */
export async function calibratePythonSem(
  baseUrl: string,
  fileBase64: string,
  filename: string,
  options: { useOcr?: boolean; useMetadata?: boolean; lang?: 'zh' | 'en'; apiToken?: string } = {}
): Promise<PythonCalibrateResult> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const res = await fetch(`${clean}/api/v1/sem/calibrate`, {
    method: 'POST',
    headers: buildDlHeaders(options.apiToken, true),
    body: JSON.stringify({
      file: fileBase64,
      filename,
      use_ocr: options.useOcr ?? true,
      use_metadata: options.useMetadata ?? true,
      lang: options.lang ?? 'zh',
    }),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python calibrate HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as PythonCalibrateResult;
}

/** Run Python concentric-ring encapsulin segmentation + cargo loading analysis (`POST /api/v1/sem/encapsulin`). */
export async function runPythonEncapsulin(
  baseUrl: string,
  specimen: Specimen,
  options: {
    workingGray?: Float32Array;
    sphereDiameter?: number;
    sphereSensitivity?: number;
    minDiameter?: number;
    detectCargo?: boolean;
    lang?: 'zh' | 'en';
    apiToken?: string;
  } = {}
): Promise<Record<string, unknown>> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const pixels = options.workingGray ?? specimen.gray;
  const res = await fetch(`${clean}/api/v1/sem/encapsulin`, {
    method: 'POST',
    headers: buildDlHeaders(options.apiToken, true),
    body: JSON.stringify({
      pixels: float32ToBase64(pixels),
      width: specimen.width,
      height: specimen.height,
      crop_rows: specimen.calibration.cropRows ?? null,
      pixel_size: specimen.calibration.confirmed ? specimen.calibration.pixelSize : null,
      unit: specimen.calibration.spaceUnit,
      sphere_diameter: options.sphereDiameter ?? 0,
      sphere_sensitivity: options.sphereSensitivity ?? 0.5,
      min_diameter: options.minDiameter ?? 20,
      detect_cargo: options.detectCargo ?? true,
      lang: options.lang ?? 'zh',
    }),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python encapsulin HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as Record<string, unknown>;
}

/** Query available Python fluorescence models & commercial-safe priority (`GET /api/v1/fluo/models`). */
export async function getPythonFluoModels(
  baseUrl: string,
  apiToken?: string
): Promise<{
  auto_priority: string[];
  models: Array<{ id: string; name: string; available: boolean; reason: string; commercial_safe: boolean }>;
}> {
  const clean = baseUrl.trim().replace(/\/+$/, '');
  const res = await fetch(`${clean}/api/v1/fluo/models`, {
    method: 'GET',
    headers: buildDlHeaders(apiToken, false),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Python fluo models HTTP ${res.status}: ${txt.slice(0, 200)}`);
  }
  return (await res.json()) as {
    auto_priority: string[];
    models: Array<{ id: string; name: string; available: boolean; reason: string; commercial_safe: boolean }>;
  };
}

