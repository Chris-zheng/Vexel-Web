import { describe, expect, it } from 'vitest';
import {
  DEFAULT_UI_PREFS,
  SKIPPABLE_WORKFLOW_STEPS,
  WORKFLOW_STEPS,
  detectShortcutConflicts,
  deterministicInstanceColor,
  matchesShortcutEvent,
  nextWorkflowStep,
  prevWorkflowStep,
  resolveShortcuts,
} from '../src/engine/uiPreferences';
import { detectDesktopPythonEnv, mapRecipeToPythonSem } from '../src/engine/pythonBridge';
import type { UnifiedRecipe } from '../src/types/vexel';

function fakeKeyEvent(
  key: string,
  mods: { ctrl?: boolean; alt?: boolean; shift?: boolean; meta?: boolean } = {}
): KeyboardEvent {
  return {
    key,
    ctrlKey: Boolean(mods.ctrl),
    altKey: Boolean(mods.alt),
    shiftKey: Boolean(mods.shift),
    metaKey: Boolean(mods.meta),
  } as KeyboardEvent;
}

describe('Route 1 Unified UI — 5-step skippable workflow & shortcuts', () => {
  it('defines the 5-step workflow with steps 2..5 skippable', () => {
    expect(WORKFLOW_STEPS.map((s) => s.id)).toEqual([
      'import',
      'preprocess',
      'measure',
      'segment',
      'report',
    ]);
    expect(SKIPPABLE_WORKFLOW_STEPS.has('import')).toBe(false);
    expect(SKIPPABLE_WORKFLOW_STEPS.has('preprocess')).toBe(true);
    expect(SKIPPABLE_WORKFLOW_STEPS.has('measure')).toBe(true);
    expect(SKIPPABLE_WORKFLOW_STEPS.has('segment')).toBe(true);
    expect(SKIPPABLE_WORKFLOW_STEPS.has('report')).toBe(true);
    expect(nextWorkflowStep('import')).toBe('preprocess');
    expect(nextWorkflowStep('report')).toBeNull();
    expect(prevWorkflowStep('import')).toBeNull();
    expect(prevWorkflowStep('segment')).toBe('measure');
  });

  it('has zero shortcut conflicts for both Vexel and ImageJ default presets', () => {
    const vexelMap = resolveShortcuts({ ...DEFAULT_UI_PREFS, shortcutPreset: 'vexel' });
    const imagejMap = resolveShortcuts({ ...DEFAULT_UI_PREFS, shortcutPreset: 'imagej' });
    expect(Object.keys(detectShortcutConflicts(vexelMap))).toHaveLength(0);
    expect(Object.keys(detectShortcutConflicts(imagejMap))).toHaveLength(0);
  });

  it('detects custom shortcut conflicts accurately', () => {
    const map = resolveShortcuts({
      ...DEFAULT_UI_PREFS,
      shortcutOverrides: {
        toggle_overlay: 'Shift+B',
      },
    });
    const conflicts = detectShortcutConflicts(map);
    expect(conflicts['shift+b']).toContain('toggle_overlay');
    expect(conflicts['shift+b']).toContain('toggle_split');
  });

  it('matches shortcut keyboard events including modifiers and punctuation', () => {
    expect(matchesShortcutEvent(fakeKeyEvent('s', { alt: true }), 'Alt+S')).toBe(true);
    expect(matchesShortcutEvent(fakeKeyEvent('s'), 'Alt+S')).toBe(false);
    expect(
      matchesShortcutEvent(fakeKeyEvent('Delete', { ctrl: true, shift: true }), 'Ctrl+Shift+Delete')
    ).toBe(true);
    expect(matchesShortcutEvent(fakeKeyEvent(',', { ctrl: true }), 'Ctrl+,')).toBe(true);
    expect(matchesShortcutEvent(fakeKeyEvent('F1'), 'F1')).toBe(true);
    expect(matchesShortcutEvent(fakeKeyEvent('h'), 'H')).toBe(true);
  });

  it('produces deterministic pseudocolor values per object ID', () => {
    const c1 = deterministicInstanceColor(7);
    const c2 = deterministicInstanceColor(7);
    const c3 = deterministicInstanceColor(8);
    expect(c1).toBe(c2);
    expect(c1).not.toBe(c3);
    expect(c1).toMatch(/^hsl\(/);
  });
});

describe('Route 1 Python Bridge — Recipe translation & desktop env', () => {
  it('translates preprocessing including multiscale_fusion and SEM segmentation recipe', () => {
    const recipe: UnifiedRecipe = {
      schemaVersion: 1,
      id: 'sem_particles',
      name: 'SEM Particles',
      nameZh: 'SEM 颗粒分析',
      nameEn: 'SEM Particles',
      modality: 'sem',
      descriptionZh: '',
      descriptionEn: '',
      seed: 42,
      qcRules: [],
      steps: [
        {
          id: 's1',
          op: 'sem.destripe',
          enabled: true,
          params: { direction: 'horizontal', strength: 0.6 },
        },
        {
          id: 's2',
          op: 'sem.denoise',
          enabled: false,
          params: { sigma: 1.5 },
        },
        {
          id: 's3',
          op: 'preprocess.multiscale_fusion',
          enabled: true,
          params: { strength: 0.78, denoiseSigma: 0.9 },
        },
        {
          id: 's4',
          op: 'sem.particles',
          enabled: true,
          params: { polarity: 'bright', minAreaPx: 50, thresholdOffset: 6 },
        },
      ],
    };

    const mapped = mapRecipeToPythonSem(recipe);
    expect(mapped.semRecipe).toBe('particles');
    expect(mapped.params.polarity).toBe('bright');
    expect(mapped.params.offset).toBe(6);
    expect(mapped.processingSteps.map((s) => s.op)).toEqual(['destripe', 'multiscale_fusion']);
    expect(mapped.processingSteps[1].params.blend).toBe(0.78);
  });

  it('defaults to safe loopback configuration when window is unavailable', () => {
    const env = detectDesktopPythonEnv();
    expect(env.isDesktopShell).toBe(false);
    expect(env.defaultEngineMode).toBe('web');
    expect(env.defaultPythonUrl).toBe('http://127.0.0.1:8765');
  });
});
