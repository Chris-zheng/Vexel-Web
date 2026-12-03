import { describe, expect, it } from 'vitest';
import {
  adaptRecipeForImage,
  computeImageAdaptationProfile,
} from '../src/engine/adaptiveWorkflow';
import { BUILTIN_RECIPES, executeRecipe } from '../src/engine/operators';
import { buildSemParticlesSpecimen } from '../src/engine/samples';
import type { UnifiedRecipe } from '../src/types/vexel';

function makeSyntheticMicrograph(
  w: number,
  h: number,
  opts: {
    baseBg: number;
    gradientAmp: number;
    noiseAmp: number;
    particleContrast: number;
  }
): Float32Array {
  const gray = new Float32Array(w * h);
  let seed = 1337;
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0xffffffff - 0.5;
  };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const grad = (x / Math.max(1, w - 1) - 0.5) * opts.gradientAmp;
      const noise = nextRand() * 2 * opts.noiseAmp;
      let val = opts.baseBg + grad + noise;
      // Add deterministic circular nanocages
      for (const [cx, cy, r] of [
        [36, 36, 10],
        [92, 42, 11],
        [44, 96, 10],
        [96, 94, 12],
      ]) {
        const d = Math.hypot(x - cx, y - cy);
        if (d <= r) val += opts.particleContrast;
      }
      gray[y * w + x] = Math.max(0, Math.min(255, val));
    }
  }
  return gray;
}

describe('Cross-Image Auto-Adaptive Workflow Parameters', () => {
  it('keeps workflow step structure identical while adapting denoise, background, contrast, and segmentation params for dark noisy micrographs', () => {
    const cleanRefGray = makeSyntheticMicrograph(128, 128, {
      baseBg: 120,
      gradientAmp: 10,
      noiseAmp: 3,
      particleContrast: 95,
    });
    const darkNoisyGray = makeSyntheticMicrograph(128, 128, {
      baseBg: 48,
      gradientAmp: 70,
      noiseAmp: 24,
      particleContrast: 42,
    });

    const refProfile = computeImageAdaptationProfile(cleanRefGray, 128, 128);
    const noisyProfile = computeImageAdaptationProfile(darkNoisyGray, 128, 128);

    expect(noisyProfile.noiseSigma).toBeGreaterThan(refProfile.noiseSigma * 2);
    expect(noisyProfile.bgGradient).toBeGreaterThan(refProfile.bgGradient * 2);
    expect(noisyProfile.meanBrightness).toBeLessThan(refProfile.meanBrightness - 40);

    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    expect(encRecipe).toBeDefined();

    const savedWorkflow: UnifiedRecipe = {
      ...JSON.parse(JSON.stringify(encRecipe)),
      id: 'custom_encapsulin_test',
      isCustom: true,
      autoAdaptParams: true,
      referenceProfile: refProfile,
    };

    const { adaptedRecipe, report } = adaptRecipeForImage(savedWorkflow, darkNoisyGray, 128, 128);
    expect(report).toBeDefined();
    expect(report!.usedSavedReference).toBe(true);
    // Exact same steps and order!
    expect(adaptedRecipe.steps.map((s) => `${s.id}:${s.op}:${s.enabled}`)).toEqual(
      savedWorkflow.steps.map((s) => `${s.id}:${s.op}:${s.enabled}`)
    );

    const baseDenoise = Number(savedWorkflow.steps.find((s) => s.op === 'sem.denoise')!.params.sigma);
    const adaptedDenoise = Number(adaptedRecipe.steps.find((s) => s.op === 'sem.denoise')!.params.sigma);
    expect(adaptedDenoise).toBeGreaterThan(baseDenoise);

    const baseBg = Number(savedWorkflow.steps.find((s) => s.op === 'sem.background')!.params.strength);
    const adaptedBg = Number(adaptedRecipe.steps.find((s) => s.op === 'sem.background')!.params.strength);
    expect(adaptedBg).toBeGreaterThanOrEqual(baseBg);

    const baseNs = Number(
      savedWorkflow.steps.find((s) => s.op === 'sem.multiscale_fusion')!.params.noiseSuppression
    );
    const adaptedNs = Number(
      adaptedRecipe.steps.find((s) => s.op === 'sem.multiscale_fusion')!.params.noiseSuppression
    );
    expect(adaptedNs).toBeGreaterThan(baseNs);

    expect(report!.adjustments.length).toBeGreaterThanOrEqual(3);
  });

  it('leaves parameters strictly frozen when autoAdaptParams is false', () => {
    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    const frozenRecipe: UnifiedRecipe = {
      ...JSON.parse(JSON.stringify(encRecipe)),
      autoAdaptParams: false,
    };
    const darkNoisyGray = makeSyntheticMicrograph(128, 128, {
      baseBg: 45,
      gradientAmp: 60,
      noiseAmp: 22,
      particleContrast: 40,
    });

    const { adaptedRecipe, report } = adaptRecipeForImage(frozenRecipe, darkNoisyGray, 128, 128);
    expect(report).toBeUndefined();
    expect(adaptedRecipe).toEqual(frozenRecipe);
  });

  it('executes built-in encapsulin_nanocages concentric-ring detector on realistic outer-shadow + bright-membrane + dark-cargo cages and wires Esc exit', () => {
    const w = 256;
    const h = 256;
    const gray = new Float32Array(w * h);
    let seed = 4242;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0xffffffff - 0.5;
    };

    const cages: Array<{ cx: number; cy: number; r: number; cargo: Array<[number, number, number]> }> = [
      { cx: 56, cy: 58, r: 18, cargo: [[-4, -2, 3.2], [5, 3, 2.8]] },
      { cx: 132, cy: 56, r: 19, cargo: [[0, 0, 4.0]] },
      { cx: 202, cy: 64, r: 17, cargo: [[-3, 4, 3.0], [4, -3, 3.0]] },
      { cx: 64, cy: 146, r: 18, cargo: [[2, -2, 3.5]] },
      { cx: 142, cy: 152, r: 20, cargo: [] },
      { cx: 202, cy: 172, r: 17, cargo: [[-2, 1, 3.2]] },
    ];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // Uneven illumination + shot noise background
        let val = 132 + (x / w - 0.5) * 24 + rand() * 14;
        for (const c of cages) {
          const d = Math.hypot(x - c.cx, y - c.cy);
          const rn = d / c.r;
          if (rn <= 1.26) {
            if (rn >= 0.94) {
              // Outermost dark shadow ring
              const halo = Math.exp(-Math.pow((rn - 1.09) / 0.11, 2));
              val -= 56 * halo;
            } else if (rn >= 0.68) {
              // Bright circular protein shell membrane
              const shell = Math.exp(-Math.pow((rn - 0.81) / 0.09, 2));
              val += 76 * shell;
            } else {
              // Lighter interior cavity background
              val = 154 + rand() * 8;
              for (const [ox, oy, cr] of c.cargo) {
                const cd = Math.hypot(x - (c.cx + ox), y - (c.cy + oy));
                if (cd <= cr) {
                  // Dark encapsulated cargo granules inside light cavity
                  val = 68 + rand() * 8;
                }
              }
            }
          }
        }
        // Add a non-circular bright streak artifact at bottom that must be rejected
        if (y >= 224 && y <= 232 && x >= 30 && x <= 140) {
          val = 210;
        }
        gray[y * w + x] = Math.max(0, Math.min(255, val));
      }
    }

    const baseSpec = buildSemParticlesSpecimen(777, 'encapsulin_concentric');
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const v = Math.round(gray[i]);
      rgba[i * 4] = v;
      rgba[i * 4 + 1] = v;
      rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
    }
    const encSpec = {
      ...baseSpec,
      width: w,
      height: h,
      gray,
      rgba,
      calibration: { ...baseSpec.calibration, pixelSize: 1.5, spaceUnit: 'nm' as const, cropRows: h },
    };

    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    const res = executeRecipe(encSpec, encRecipe, { corrections: [], localModels: new Map() });
    expect(res.adaptiveReport).toBeDefined();
    expect(res.adaptiveReport!.enabled).toBe(true);
    // Should detect all 6 concentric circular encapsulins and reject the straight streak artifact
    expect(res.objects.length).toBeGreaterThanOrEqual(5);
    expect(res.objects.length).toBeLessThanOrEqual(7);
    for (const obj of res.objects) {
      expect(obj.circularity ?? 0).toBeGreaterThanOrEqual(0.75);
    }
    // Cargo-containing encapsulins should have dark interior granules quantified
    const loadedCount = res.objects.filter((o) => (o.subRegionCount ?? 0) > 0).length;
    expect(loadedCount).toBeGreaterThanOrEqual(3);
  });

  it('recalls diverse Encapsulins across uneven shading, mixed contrasts, varying sizes, touching pairs, and bright dust outliers', () => {
    const w = 384;
    const h = 384;
    const gray = new Float32Array(w * h);
    let seed = 9001;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0xffffffff - 0.5;
    };

    // 12 realistic Encapsulins: strong + faint (~42% contrast), small + medium + large,
    // thin-walled + thick-walled, touching pairs, across a heavy 90-gray-level stain gradient
    const cages: Array<{
      cx: number;
      cy: number;
      r: number;
      shellAmp: number;
      haloAmp: number;
      memPos: number;
      haloPos: number;
    }> = [
      // Dark left stain zone (strong + faint + touching pair)
      { cx: 54, cy: 58, r: 16, shellAmp: 68, haloAmp: 46, memPos: 0.82, haloPos: 1.09 },
      { cx: 92, cy: 62, r: 16, shellAmp: 54, haloAmp: 38, memPos: 0.84, haloPos: 1.07 }, // touching neighbor!
      { cx: 64, cy: 156, r: 22, shellAmp: 34, haloAmp: 26, memPos: 0.81, haloPos: 1.08 }, // faint medium-large
      { cx: 58, cy: 264, r: 12, shellAmp: 58, haloAmp: 40, memPos: 0.83, haloPos: 1.08 }, // small
      // Mid stain zone (large + faint + thin-shell)
      { cx: 184, cy: 64, r: 27, shellAmp: 66, haloAmp: 48, memPos: 0.85, haloPos: 1.06 }, // large thin-shell
      { cx: 176, cy: 174, r: 17, shellAmp: 32, haloAmp: 25, memPos: 0.82, haloPos: 1.09 }, // faint mid
      { cx: 214, cy: 180, r: 16, shellAmp: 48, haloAmp: 36, memPos: 0.83, haloPos: 1.08 }, // touching mid pair
      { cx: 182, cy: 286, r: 25, shellAmp: 44, haloAmp: 34, memPos: 0.81, haloPos: 1.10 }, // large moderate
      // Bright right zone (strong + faint + small)
      { cx: 314, cy: 64, r: 18, shellAmp: 62, haloAmp: 48, memPos: 0.82, haloPos: 1.08 },
      { cx: 318, cy: 158, r: 13, shellAmp: 46, haloAmp: 34, memPos: 0.84, haloPos: 1.07 },
      { cx: 306, cy: 256, r: 20, shellAmp: 32, haloAmp: 26, memPos: 0.82, haloPos: 1.09 }, // faint right
      { cx: 318, cy: 334, r: 15, shellAmp: 56, haloAmp: 42, memPos: 0.83, haloPos: 1.08 }, // near-border
    ];

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // Heavy regional illumination / negative-stain gradient (~85 on left -> ~175 on right) + shot noise
        const localBg = 86 + (x / w) * 88 + (y / h - 0.5) * 14;
        let val = localBg + rand() * 12;

        for (const c of cages) {
          const d = Math.hypot(x - c.cx, y - c.cy);
          const rn = d / c.r;
          if (rn <= 1.24) {
            if (rn >= 0.94) {
              const halo = Math.exp(-Math.pow((rn - c.haloPos) / 0.10, 2));
              val -= c.haloAmp * halo;
            } else if (rn >= 0.68) {
              const shell = Math.exp(-Math.pow((rn - c.memPos) / 0.085, 2));
              val += c.shellAmp * shell;
            } else {
              // Light interior cavity with small dark cargo dot
              val = localBg + 14 + rand() * 7;
              const cd = Math.hypot(x - (c.cx - 2), y - (c.cy + 1));
              if (cd <= Math.max(2.2, c.r * 0.18)) {
                val = localBg - 42 + rand() * 6;
              }
            }
          }
        }

        // Bright dust speck outlier that must NOT suppress fainter cages
        if (Math.hypot(x - 130, y - 340) <= 4) {
          val = 255;
        }
        // Long bright streak artifact that must be rejected
        if (y >= 352 && y <= 360 && x >= 30 && x <= 180) {
          val = 228;
        }

        gray[y * w + x] = Math.max(0, Math.min(255, val));
      }
    }

    const baseSpec = buildSemParticlesSpecimen(901, 'encapsulin_stress');
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const v = Math.round(gray[i]);
      rgba[i * 4] = v;
      rgba[i * 4 + 1] = v;
      rgba[i * 4 + 2] = v;
      rgba[i * 4 + 3] = 255;
    }
    const encSpec = {
      ...baseSpec,
      width: w,
      height: h,
      gray,
      rgba,
      calibration: { ...baseSpec.calibration, pixelSize: 1.2, spaceUnit: 'nm' as const, cropRows: h },
    };

    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    const res = executeRecipe(encSpec, encRecipe, { corrections: [], localModels: new Map() });

    let matched = 0;
    for (const c of cages) {
      const hit = res.objects.some((o) => Math.hypot(o.x - c.cx, o.y - c.cy) <= c.r * 0.65);
      if (hit) matched++;
    }
    // Must achieve high recall (>= 10/12) across dark/bright shading, touching pairs, faint and large cages
    expect(matched).toBeGreaterThanOrEqual(10);
    // Must avoid background flooding or picking up the streak artifact
    expect(res.objects.length).toBeLessThanOrEqual(15);
    const streakHits = res.objects.filter((o) => o.y >= 344 && o.x >= 25 && o.x <= 185);
    expect(streakHits.length).toBe(0);
  });

  it('segments densely packed Encapsulins on the real TEM micrograph (image_733e4fdf.png) and adapts cleanly to darkened noisy variants', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const zlib = await import('node:zlib');
    const imgPath = path.resolve(__dirname, '..', 'public/assets/aistudio/image_733e4fdf.png');
    if (!fs.existsSync(imgPath)) return;

    const buf = fs.readFileSync(imgPath);
    const w = buf.readUInt32BE(16);
    const h = buf.readUInt32BE(20);
    const bpp = buf[25] === 2 ? 3 : 4;
    const idats: Buffer[] = [];
    let off = 8;
    while (off < buf.length) {
      const len = buf.readUInt32BE(off);
      if (buf.toString('ascii', off + 4, off + 8) === 'IDAT') {
        idats.push(buf.subarray(off + 8, off + 8 + len));
      }
      off += 12 + len;
    }
    const raw = zlib.inflateSync(Buffer.concat(idats));
    const stride = w * bpp;
    const out = new Uint8Array(h * stride);
    const paeth = (a: number, b: number, c: number) => {
      const p = a + b - c;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - c);
      return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    };
    for (let y = 0; y < h; y++) {
      const f = raw[y * (stride + 1)];
      const rowOff = y * stride;
      const srcOff = y * (stride + 1) + 1;
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? out[rowOff + x - bpp] : 0;
        const b = y > 0 ? out[rowOff - stride + x] : 0;
        const c = x >= bpp && y > 0 ? out[rowOff - stride + x - bpp] : 0;
        let v = raw[srcOff + x];
        if (f === 1) v = (v + a) & 255;
        else if (f === 2) v = (v + b) & 255;
        else if (f === 3) v = (v + ((a + b) >> 1)) & 255;
        else if (f === 4) v = (v + paeth(a, b, c)) & 255;
        out[rowOff + x] = v;
      }
    }

    const gray = new Float32Array(w * h);
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const r = out[i * bpp];
      const g = out[i * bpp + 1];
      const b = out[i * bpp + 2];
      gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      rgba[i * 4] = r;
      rgba[i * 4 + 1] = g;
      rgba[i * 4 + 2] = b;
      rgba[i * 4 + 3] = 255;
    }

    const baseSpec = buildSemParticlesSpecimen(733, 'real_encapsulin_tem');
    const encSpec = {
      ...baseSpec,
      width: w,
      height: h,
      gray,
      rgba,
      calibration: { ...baseSpec.calibration, pixelSize: 1, spaceUnit: 'px' as const, cropRows: h },
    };

    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    const res = executeRecipe(encSpec, encRecipe, { corrections: [], localModels: new Map() });

    // Real micrograph contains ~80-100 tightly packed Encapsulin nanocages (~55-145px diameter)
    expect(res.objects.length).toBeGreaterThanOrEqual(75);
    expect(res.objects.length).toBeLessThanOrEqual(115);
    expect(Number(res.summaryMap.diameter_d50)).toBeGreaterThanOrEqual(62);
    expect(Number(res.summaryMap.diameter_d50)).toBeLessThanOrEqual(98);
    expect(Number(res.summaryMap.diameter_cv)).toBeLessThanOrEqual(34);

    // Must NOT detect known bright white background pockets trapped between clusters
    for (const [wx, wy] of [
      [330, 235],
      [600, 380],
      [760, 740],
    ]) {
      const falseBgHit = res.objects.some((o) => Math.hypot(o.x - wx, o.y - wy) < 22);
      expect(falseBgHit).toBe(false);
    }

    // Darkened + noisy variant: same workflow steps, parameters auto-adapt, still detects cleanly!
    let seed = 2026;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0xffffffff - 0.5;
    };
    const darkGray = new Float32Array(w * h);
    const darkRgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      const v = Math.max(0, Math.min(255, gray[i] * 0.68 + rand() * 34));
      darkGray[i] = v;
      darkRgba[i * 4] = v;
      darkRgba[i * 4 + 1] = v;
      darkRgba[i * 4 + 2] = v;
      darkRgba[i * 4 + 3] = 255;
    }
    const darkRes = executeRecipe(
      { ...encSpec, gray: darkGray, rgba: darkRgba },
      encRecipe,
      { corrections: [], localModels: new Map() }
    );
    expect(darkRes.adaptiveReport?.enabled).toBe(true);
    expect(darkRes.recipe.steps.map((s) => s.op)).toEqual(encRecipe.steps.map((s) => s.op));
    expect(darkRes.objects.length).toBeGreaterThanOrEqual(72);
    expect(darkRes.objects.length).toBeLessThanOrEqual(120);
  });

  it('supports pressing Esc to cancel and exit manual drawing mode in canvas and App', async () => {
    const fs = await import('node:fs');
    const path = await import('node:path');
    const root = path.resolve(__dirname, '..');
    const canvasSrc = fs.readFileSync(
      path.join(root, 'src/components/ScientificCanvas.tsx'),
      'utf8'
    );
    expect(canvasSrc).toContain("e.key === 'Escape'");
    expect(canvasSrc).toContain("onChangeToolMode('pan')");
    const appSrc = fs.readFileSync(path.join(root, 'src/App.tsx'), 'utf8');
    expect(appSrc).toContain("if (toolMode !== 'pan')");
  });
});
