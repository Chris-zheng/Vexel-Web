import type {
  DetectionObject,
  Lang,
  OverlayShape,
  RoiRect,
  RunResult,
  Specimen,
  SummaryMetric,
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
      case 'preprocess.multiscale_fusion':
        processingSteps.push({
          op: 'multiscale_fusion',
          enabled: true,
          params: {
            blend: Number(step.params.strength ?? step.params.blend ?? 0.65),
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
