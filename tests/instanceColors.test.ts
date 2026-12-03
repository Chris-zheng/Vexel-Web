import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  CLASS_COLOR_META,
  INSTANCE_PALETTE,
  MASK_FILL_ALPHA,
  assignNeighborDistinctColors,
  colorWithAlpha,
  getObjectClassMeta,
  isClassificationMetricKey,
  summarizeObjectClasses,
} from '../src/engine/instanceColors';
import { DEFAULT_UI_PREFS } from '../src/engine/uiPreferences';
import type { DetectionObject, OverlayShape } from '../src/types/vexel';

describe('Instance Mask Visualization, Persistent Recipe List & Opt-In Classification', () => {
  it('assigns strictly distinct colors to all touching / adjacent particles in a dense grid', () => {
    // 4x4 tightly touching grid of circles (radius 15, spacing 30 -> every 4-neighbor touches)
    const shapes: OverlayShape[] = [];
    const radius = 15;
    const spacing = 30;
    let id = 1;
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        shapes.push({
          id: `p_${row}_${col}`,
          kind: 'circle',
          points: [
            [40 + col * spacing, 40 + row * spacing],
            [radius, radius],
          ],
          color: '#22D3EE',
          fill: '#22D3EE18',
          objectId: id++,
          layer: 'segmentation',
        });
      }
    }

    const colorMap = assignNeighborDistinctColors(shapes);
    expect(colorMap.size).toBe(16);

    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 4; col++) {
        const cur = colorMap.get(`p_${row}_${col}`);
        expect(cur).toBeDefined();
        expect(INSTANCE_PALETTE).toContain(cur);
        if (col + 1 < 4) {
          expect(cur).not.toBe(colorMap.get(`p_${row}_${col + 1}`));
        }
        if (row + 1 < 4) {
          expect(cur).not.toBe(colorMap.get(`p_${row + 1}_${col}`));
        }
      }
    }
  });

  it('uses high-visibility semi-transparent fill opacity (>= 0.42) and defaults overlayStyle to fill', () => {
    expect(MASK_FILL_ALPHA).toBeGreaterThanOrEqual(0.42);
    expect(DEFAULT_UI_PREFS.overlayStyle).toBe('fill');

    const rgba = colorWithAlpha('#06B6D4', MASK_FILL_ALPHA);
    expect(rgba).toBe(`rgba(6, 182, 212, ${MASK_FILL_ALPHA})`);
  });

  it('maps semantic classes cleanly and filters classification/QC KPI keys when disabled', () => {
    const objects: DetectionObject[] = [
      { id: 1, kind: 'particle', x: 10, y: 10, cls: 'normal', flagged: false, confidence: 0.95 },
      { id: 2, kind: 'particle', x: 40, y: 10, cls: 'agglomerate', flagged: true, confidence: 0.8 },
      { id: 3, kind: 'particle', x: 70, y: 10, cls: 'irregular', flagged: true, confidence: 0.82 },
      { id: 4, kind: 'particle', x: 100, y: 10, cls: 'outlier', flagged: true, confidence: 0.7 },
    ];

    expect(getObjectClassMeta(objects[0]).color).toBe(CLASS_COLOR_META.normal.color);
    expect(getObjectClassMeta(objects[1]).color).toBe(CLASS_COLOR_META.agglomerate.color);
    expect(getObjectClassMeta(objects[2]).color).toBe(CLASS_COLOR_META.irregular.color);
    expect(getObjectClassMeta(objects[3]).color).toBe(CLASS_COLOR_META.outlier.color);

    const summary = summarizeObjectClasses(objects);
    expect(summary).toHaveLength(4);
    expect(summary.find((s) => s.key === 'normal')?.isPass).toBe(true);
    expect(summary.find((s) => s.key === 'outlier')?.isPass).toBe(false);

    expect(isClassificationMetricKey('class_summary')).toBe(true);
    expect(isClassificationMetricKey('flagged_pct')).toBe(true);
    expect(isClassificationMetricKey('missing_holes')).toBe(true);
    expect(isClassificationMetricKey('particle_count')).toBe(false);
    expect(isClassificationMetricKey('mean_diameter')).toBe(false);
  });

  it('keeps recipe list open without auto-hiding and keeps classification disabled by default', () => {
    const root = path.resolve(__dirname, '..');
    const segSrc = fs.readFileSync(
      path.join(root, 'src/components/inspector/SegmentStepPanel.tsx'),
      'utf8'
    );
    expect(segSrc).toContain('useState(true)');
    expect(segSrc).not.toContain('setRecipePickerOpen(false)');

    const appSrc = fs.readFileSync(path.join(root, 'src/App.tsx'), 'utf8');
    expect(appSrc).toContain('useState(false)');
    expect(appSrc).toMatch(/\[classificationEnabled,\s*setClassificationEnabled\]\s*=\s*useState\(false\)/);
  });
});
