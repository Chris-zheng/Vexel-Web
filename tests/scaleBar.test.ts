import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { computeScaleBarLayout, formatScaleBarValue } from '../src/engine/scaleBar';

describe('Calibrated Scale Bar bottom-right anchoring & Canvas transform integrity', () => {
  it('always anchors the scale bar strictly inside the bottom-right corner across image sizes and calibrations', () => {
    const cases: Array<{
      w: number;
      h: number;
      pxSize: number;
      unit: string;
      zoom?: number;
    }> = [
      { w: 512, h: 384, pxSize: 0.45, unit: 'µm', zoom: 1.5 },
      { w: 2048, h: 1536, pxSize: 2.4, unit: 'nm', zoom: 0.45 },
      { w: 128, h: 128, pxSize: 10, unit: 'µm', zoom: 3.0 },
      { w: 1024, h: 768, pxSize: 1e-7, unit: 'mm', zoom: 0.8 },
      { w: 640, h: 480, pxSize: 500, unit: 'nm', zoom: 1.0 },
      { w: 800, h: 600, pxSize: 0.0031, unit: 'mm', zoom: 1.2 },
    ];

    for (const c of cases) {
      const sb = computeScaleBarLayout(c.w, c.h, c.pxSize, c.unit, { zoom: c.zoom });
      // Strictly inside image bounds
      expect(sb.boxX).toBeGreaterThanOrEqual(0);
      expect(sb.boxY).toBeGreaterThanOrEqual(0);
      expect(sb.boxX + sb.boxW).toBeLessThanOrEqual(c.w + 0.01);
      expect(sb.boxY + sb.boxH).toBeLessThanOrEqual(c.h + 0.01);

      // Strictly anchored to bottom-right edge (right edge = w - margin, bottom edge = h - margin)
      expect(sb.boxX + sb.boxW).toBeCloseTo(c.w - sb.margin, 3);
      expect(sb.boxY + sb.boxH).toBeCloseTo(c.h - sb.margin, 3);

      // Never intrudes into the middle of the image
      expect(sb.barPx).toBeLessThanOrEqual(c.w * 0.28 + 0.01);
      expect(sb.boxX).toBeGreaterThanOrEqual(c.w * 0.45);
      expect(sb.boxY).toBeGreaterThanOrEqual(c.h * 0.65);

      // Clean label formatting without IEEE-754 noise
      expect(sb.label).not.toMatch(/000000/);
      expect(sb.label.endsWith(` ${c.unit}`)).toBe(true);
    }
  });

  it('formats physical values cleanly without floating-point noise', () => {
    expect(formatScaleBarValue(0.30000000000000004)).toBe('0.3');
    expect(formatScaleBarValue(50)).toBe('50');
    expect(formatScaleBarValue(0.002)).toBe('0.002');
  });

  it('maintains a balanced ctx.save()/ctx.restore() transform stack in ScientificCanvas render()', () => {
    const canvasPath = path.resolve(process.cwd(), 'src/components/ScientificCanvas.tsx');
    const src = fs.readFileSync(canvasPath, 'utf8');
    const lines = src.split('\n');

    const startIdx = lines.findIndex((l) => l.includes('ctx.translate(originX, originY);'));
    const endIdx = lines.findIndex(
      (l, idx) => idx > startIdx && l.includes('render(performance.now());')
    );
    expect(startIdx).toBeGreaterThan(0);
    expect(endIdx).toBeGreaterThan(startIdx);

    // Starting right before the outer ctx.save() preceding ctx.translate(originX, originY)
    let depth = 0;
    let prematureZeroBeforeEnd = false;
    const outerSaveIdx = startIdx - 1;
    expect(lines[outerSaveIdx].trim()).toBe('ctx.save();');

    for (let i = outerSaveIdx; i < endIdx; i++) {
      const line = lines[i];
      const saves = (line.match(/ctx\.save\(\)/g) || []).length;
      const restores = (line.match(/ctx\.restore\(\)/g) || []).length;
      if (saves || restores) {
        depth += saves - restores;
        // Depth must stay >= 1 throughout the entire image-space render block until the very final restore
        if (depth <= 0 && i < endIdx - 6) {
          prematureZeroBeforeEnd = true;
        }
      }
    }

    expect(prematureZeroBeforeEnd).toBe(false);
    expect(depth).toBe(0);
  });
});
