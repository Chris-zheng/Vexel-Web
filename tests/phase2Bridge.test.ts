import { describe, expect, it, vi, afterEach } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import {
  computePercentileRange,
  decodeVexelInstanceMaps,
  isVexel3ChannelModel,
} from '../src/engine/onnxRuntime';
import {
  buildRoiPolygonsPayload,
  downloadPythonTrainedOnnx,
  fetchPythonDlCapabilities,
  submitPythonRoiTrainJob,
} from '../src/engine/pythonBridge';
import type { AnnotationStroke, Specimen, TrainingRoiBox } from '../src/types/vexel';

function makeDummySpecimen(w = 64, h = 64): Specimen {
  const gray = new Float32Array(w * h);
  for (let i = 0; i < gray.length; i++) gray[i] = (i % 200) + 20;
  return {
    id: 'spec-p2-test',
    name: 'sem_particles.tif',
    modality: 'sem',
    subType: 'sem_particles',
    width: w,
    height: h,
    frames: 1,
    channels: 1,
    gray,
    rgba: new Uint8ClampedArray(w * h * 4),
    sha256: 'deadbeef01234567',
    calibration: {
      pixelSize: 2.5,
      spaceUnit: 'nm',
      confirmed: true,
      source: 'metadata',
    },
    descriptionZh: '测试样品',
    descriptionEn: 'Test specimen',
  };
}

describe('Phase 2 Vexel 3-Channel ONNX Runtime Parity', () => {
  it('computes 0.5%–99.5% percentile bounds robust to hot/dead pixel outliers', () => {
    const w = 100;
    const h = 100;
    const gray = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      gray[i] = 50 + (i % 101); // uniform [50, 150]
    }
    // Inject extreme outliers (<0.1% of pixels)
    gray[0] = 0;
    gray[1] = 255;
    gray[2] = 255;

    const { lo, hi } = computePercentileRange(gray, w, h, 0.5, 99.5);
    expect(lo).toBeGreaterThanOrEqual(48);
    expect(lo).toBeLessThanOrEqual(55);
    expect(hi).toBeGreaterThanOrEqual(145);
    expect(hi).toBeLessThanOrEqual(152);
  });

  it('decodes Vexel 3-channel (fg, boundary, centre) sigmoids and carves touching particle necks', () => {
    // 1x3x1x3 NCHW logits:
    // pixel 0: particle core (fg=+5, boundary=-5, centre=+5) -> high prob
    // pixel 1: touching neck (fg=+4, boundary=+5, centre=-5) -> strongly suppressed
    // pixel 2: background   (fg=-5, boundary=-5, centre=-5) -> near zero
    const data = new Float32Array([
      // ch 0: fg
      5.0, 4.0, -5.0,
      // ch 1: boundary
      -5.0, 5.0, -5.0,
      // ch 2: centre
      5.0, -5.0, -5.0,
    ]);
    const decoded = decodeVexelInstanceMaps({ data, dims: [1, 3, 1, 3] }, 3, 1);
    expect(decoded.outW).toBe(3);
    expect(decoded.outH).toBe(1);
    expect(decoded.prob[0]).toBeGreaterThan(0.95);
    expect(decoded.prob[1]).toBeLessThan(0.22);
    expect(decoded.prob[2]).toBeLessThan(0.02);
    expect(decoded.boundary[1]).toBeGreaterThan(0.99);
    expect(decoded.centre[0]).toBeGreaterThan(0.99);
  });

  it('auto-detects Vexel 3-channel models strictly by output contract', () => {
    expect(
      isVexel3ChannelModel({ outputName: 'maps', outputDims: [1, 3, 'H', 'W'] })
    ).toBe(true);
    expect(
      isVexel3ChannelModel({ outputName: 'logits', outputDims: [1, 3, 256, 256] })
    ).toBe(false);
    expect(
      isVexel3ChannelModel({ outputName: 'maps', outputDims: [1, 1, 256, 256] })
    ).toBe(false);
  });
});

describe('Phase 2 Python Deep Engine Bridge', () => {
  const origFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = origFetch;
    vi.restoreAllMocks();
  });

  it('converts Multi-ROI boxes + strokes into Python polygon payload while excluding background strokes', () => {
    const rois: TrainingRoiBox[] = [
      { id: 'roi-1', label: 'ROI 1', rect: { x: 0, y: 0, width: 40, height: 40 } },
      { id: 'roi-tiny', label: 'Too Small', rect: { x: 0, y: 0, width: 8, height: 8 } },
      { id: 'roi-2', label: 'ROI 2', rect: { x: 50, y: 50, width: 40, height: 40 } },
    ];
    const strokes: AnnotationStroke[] = [
      {
        id: 's-fg-1',
        classId: 1,
        radius: 2,
        points: [
          [10, 10],
          [20, 10],
          [20, 20],
          [10, 20],
        ],
        source: 'sam_click',
      },
      {
        id: 's-bg',
        classId: 2,
        radius: 4,
        points: [
          [5, 5],
          [15, 5],
          [15, 15],
        ],
        source: 'brush',
      },
      {
        id: 's-fg-2',
        classId: 1,
        radius: 2,
        points: [
          [60, 60],
          [72, 60],
          [72, 72],
          [60, 72],
        ],
        source: 'brush_loop',
      },
    ];

    const payload = buildRoiPolygonsPayload(rois, strokes);
    expect(payload).toHaveLength(2);
    expect(payload[0]).toMatchObject({ id: 'roi-1', x: 0, y: 0, width: 40, height: 40 });
    expect(payload[0].polygons).toHaveLength(1);
    expect(payload[1]).toMatchObject({ id: 'roi-2', x: 50, y: 50, width: 40, height: 40 });
    expect(payload[1].polygons).toHaveLength(1);
  });

  it('sends Bearer token header & parses capabilities / train submit / ONNX download', async () => {
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = (init?.headers ?? {}) as Record<string, string>;
      expect(headers.Authorization).toBe('Bearer secret-token-123');

      if (url.endsWith('/api/v1/dl/capabilities')) {
        return new Response(
          JSON.stringify({
            engine: 'vexel-python',
            version: '0.3.0',
            phase: 2,
            environment: {
              torch_available: true,
              torch_version: '2.5.0',
              cuda_available: true,
              mps_available: false,
              gpu_name: 'NVIDIA RTX 4090',
              device: 'cuda',
              onnxruntime_available: true,
              onnxruntime_providers: ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            },
            can_train_roi: true,
            can_infer_onnx: true,
            can_prompt_sam: true,
            active_train_job_id: null,
            installed_models: [],
            prompt_models: [],
            allowlist: {
              archs: ['unet_xs', 'unet_s', 'unet_m'],
              lora_ranks: [0, 4, 8, 16],
              devices: ['auto', 'cuda', 'mps', 'cpu'],
              epochs_range: [1, 120],
              patch_sizes: [64, 96, 128, 160, 192, 256, 320, 384, 512],
              max_rois: 24,
            },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }

      if (url.endsWith('/api/v1/dl/train/roi')) {
        const body = JSON.parse(String(init?.body ?? '{}'));
        expect(body.arch).toBe('unet_xs');
        expect(body.freeze_encoder).toBe(true);
        expect(body.lora_rank).toBe(8);
        expect(body.register_model).toBe(true);
        expect(body.rois).toHaveLength(1);
        expect(body.rois[0]).toMatchObject({ id: 'r1', x: 0, y: 0, width: 48, height: 48 });
        return new Response(
          JSON.stringify({
            job_id: 'roi_abc123',
            status: 'queued',
            created_at: 1700000000.0,
            config: {
              model_id: 'sem-roi-unet',
              version: '1.0',
              arch: 'unet_xs',
              epochs: 20,
              patch_size: 192,
              freeze_encoder: true,
              lora_rank: 8,
              roi_count: 1,
              total_instances: 1,
            },
            progress: {},
            history: [],
            result: null,
            onnx_ready: false,
            onnx_sha256: null,
            onnx_download_url: null,
            error: null,
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }

      if (url.endsWith('/api/v1/dl/train/jobs/roi_abc123/onnx')) {
        const fakeOnnx = new Uint8Array([8, 9, 18, 5, 118, 101, 120, 101, 108]);
        return new Response(fakeOnnx, {
          status: 200,
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Vexel-Sha256': 'abcd1234',
          },
        });
      }

      return new Response('Not Found', { status: 404 });
    });
    globalThis.fetch = mockFetch as unknown as typeof fetch;

    const caps = await fetchPythonDlCapabilities('http://127.0.0.1:8765', 'secret-token-123');
    expect(caps.ok).toBe(true);
    expect(caps.data?.environment.gpu_name).toBe('NVIDIA RTX 4090');
    expect(caps.data?.can_train_roi).toBe(true);

    const spec = makeDummySpecimen();
    const job = await submitPythonRoiTrainJob(
      'http://127.0.0.1:8765',
      spec,
      [{ id: 'r1', label: 'ROI 1', rect: { x: 0, y: 0, width: 48, height: 48 } }],
      [
        {
          id: 'p1',
          classId: 1,
          radius: 2,
          points: [
            [10, 10],
            [24, 10],
            [24, 24],
            [10, 24],
          ],
        },
      ],
      { arch: 'unet_xs', epochs: 20, freezeEncoder: true, loraRank: 8, apiToken: 'secret-token-123' }
    );
    expect(job.job_id).toBe('roi_abc123');

    const dl = await downloadPythonTrainedOnnx(
      'http://127.0.0.1:8765',
      'roi_abc123',
      'secret-token-123'
    );
    expect(dl.sha256Header).toBe('abcd1234');
    expect(dl.bytes.byteLength).toBe(9);
  });
});

describe('Phase 2 Python Backend Architectural & Security Contract', () => {
  const root = path.resolve(__dirname, '..');

  it('contains all Phase 2 Python modules, benchmark script, and pytest suite with required security controls', () => {
    const unetSrc = fs.readFileSync(path.join(root, 'vexel/src/vexel/train/unet.py'), 'utf8');
    const roiSrc = fs.readFileSync(path.join(root, 'vexel/src/vexel/train/roi_finetune.py'), 'utf8');
    const benchSrc = fs.readFileSync(path.join(root, 'vexel/src/vexel/train/benchmark.py'), 'utf8');
    const dlApiSrc = fs.readFileSync(path.join(root, 'vexel/src/vexel/server/dl_api.py'), 'utf8');
    const apiSrc = fs.readFileSync(path.join(root, 'vexel/src/vexel/server/api.py'), 'utf8');
    const scriptSrc = fs.readFileSync(path.join(root, 'vexel/scripts/benchmark_phase2.py'), 'utf8');
    const pyTestSrc = fs.readFileSync(path.join(root, 'vexel/tests/test_phase2_dl.py'), 'utf8');

    expect(unetSrc).toContain('class LoRABottleneck');
    expect(unetSrc).toContain('def freeze_encoder');
    expect(roiSrc).toContain('def finetune_from_rois');
    expect(roiSrc).toContain('weights_only=True');
    expect(benchSrc).toContain('def run_benchmark');
    expect(scriptSrc).toContain('run_benchmark');
    expect(dlApiSrc).toContain('/api/v1/dl/train/roi');
    expect(dlApiSrc).toContain('/api/v1/dl/sam/predict');
    expect(dlApiSrc).toContain('is_relative_to');
    expect(apiSrc).toContain('hmac.compare_digest');
    expect(apiSrc).toContain('VEXEL_API_TOKEN');
    expect(pyTestSrc).toContain('test_roi_finetune_end_to_end');
  });
});
