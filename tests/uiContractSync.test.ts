import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import visualTokens from '../shared/ui_contract/visual_tokens.json';
import recipesSchema from '../shared/ui_contract/recipes_schema.json';
import { INSTANCE_PALETTE, MASK_FILL_ALPHA } from '../src/engine/instanceColors';

describe('Web <-> Python shared UI contract & deployment consolidation', () => {
  it('keeps Web instance palette and 60% fill alpha strictly synced with shared visual_tokens.json', () => {
    expect(visualTokens.schema_version).toBe('vexel-ui-visual-tokens/1');
    expect(INSTANCE_PALETTE).toEqual(visualTokens.instance_palette);
    expect(INSTANCE_PALETTE.length).toBe(12);
    expect(MASK_FILL_ALPHA).toBe(0.6);
    expect(visualTokens.defaults.overlay_style).toBe('pseudocolor');
  });

  it('registers encapsulin and fluorescence recipes in shared recipes_schema.json', () => {
    expect(recipesSchema.schema_version).toBe('vexel-recipes-contract/1');
    const ids = recipesSchema.recipes.map((r) => r.id);
    expect(ids).toContain('encapsulin_nanocages');
    expect(ids).toContain('fluo_cells');
    const enc = recipesSchema.recipes.find((r) => r.id === 'encapsulin_nanocages');
    expect(enc?.python_endpoint).toBe('/api/v1/sem/encapsulin');
    const fluo = recipesSchema.recipes.find((r) => r.id === 'fluo_cells');
    expect(fluo?.default_params.auto_order).toEqual(['instanseg', 'stardist', 'cellsam']);
  });

  it('retires duplicate deploy/gpu-worker scripts in favor of canonical vexel/deploy/train', () => {
    const root = process.cwd();
    for (const removed of [
      'deploy/gpu-worker/Dockerfile',
      'deploy/gpu-worker/modal_app.py',
      'deploy/gpu-worker/runpod_handler.py',
      'deploy/gpu-worker/train_worker.py',
    ]) {
      expect(fs.existsSync(path.join(root, removed))).toBe(false);
    }
    const modalSource = fs.readFileSync(path.join(root, 'vexel/deploy/train/modal_app.py'), 'utf8');
    expect(modalSource).toContain('cpu=CPU');
    expect(modalSource).toContain('memory=MEMORY_MB');
  });
});
