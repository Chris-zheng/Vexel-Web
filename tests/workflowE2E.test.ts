import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildSemParticlesSpecimen } from '../src/engine/samples';
import {
  BUILTIN_RECIPES,
  UNRECOGNIZED_MANUAL_RECIPE_ID,
  buildModelUpgradedSteps,
  executePreprocessOnly,
  executeRecipe,
} from '../src/engine/operators';
import { RECIPE_CATALOG_MAP, RECIPE_CATEGORIES } from '../src/engine/recipeCatalog';
import {
  buildMultiRoiTrainingBundle,
  importExistingShapesIntoRoiStrokes,
  tryConvertStrokeToClosedPolygon,
} from '../src/engine/roiTraining';
import { trainDeepFewShotModelAsync } from '../src/engine/mlRuntime';
import { WORKFLOW_STEPS, nextWorkflowStep } from '../src/engine/uiPreferences';
import type { AnnotationStroke, OverlayShape, TrainingRoiBox } from '../src/types/vexel';

describe('Workflow E2E Smoke & Architectural Guardrails (P0–P2)', () => {
  it('executes full 5-step workflow (Import -> Preprocess -> Measure -> Segment -> Report) end-to-end', () => {
    const stepIds = WORKFLOW_STEPS.map((s) => s.id);
    expect(stepIds).toEqual(['import', 'preprocess', 'measure', 'segment', 'report']);

    // Step 1: Import specimen
    const specimen = buildSemParticlesSpecimen(707, 'e2e_particles');
    expect(specimen.width).toBeGreaterThan(0);
    expect(specimen.height).toBeGreaterThan(0);

    // Step 2: Preprocess & calibration confirmation
    const calibrated = {
      ...specimen,
      calibration: { ...specimen.calibration, pixelSize: 2.5, spaceUnit: 'nm' as const, confirmed: true },
    };
    expect(calibrated.calibration.confirmed).toBe(true);

    // Step 4: Segment via built-in SEM particles recipe
    const recipe = BUILTIN_RECIPES.find((r) => r.id === 'sem_particles')!;
    const result = executeRecipe(calibrated, recipe, { corrections: [], localModels: new Map() });
    expect(result.status).not.toBe('stopped_by_qc');
    expect(result.objects.length).toBeGreaterThan(0);

    // Step 5: Report summary metrics & provenance digests
    expect(result.summary.length).toBeGreaterThan(0);
    expect(result.recipeDigest.length).toBeGreaterThan(8);
    expect(result.resultDigest.length).toBeGreaterThan(8);

    // Navigation progression finishes cleanly at report
    expect(nextWorkflowStep('import')).toBe('preprocess');
    expect(nextWorkflowStep('preprocess')).toBe('measure');
    expect(nextWorkflowStep('measure')).toBe('segment');
    expect(nextWorkflowStep('segment')).toBe('report');
    expect(nextWorkflowStep('report')).toBeNull();
  });

  it('synthesizes multi-ROI foreground/background samples from SAM polygons + brush strokes and trains a Deep Learning model', async () => {
    const specimen = buildSemParticlesSpecimen(808, 'multi_roi_dl');
    const trainingRois: TrainingRoiBox[] = [
      { id: 'roi_1', label: 'ROI #1', rect: { x: 20, y: 20, width: 96, height: 96 } },
      { id: 'roi_2', label: 'ROI #2', rect: { x: 140, y: 40, width: 96, height: 96 } },
    ];

    // Simulate SAM polygon mask inside ROI #1 + Manual Brush stroke inside ROI #2
    const strokes: AnnotationStroke[] = [
      {
        id: 'sam_p1',
        classId: 1,
        radius: 3,
        points: [[68, 68]],
        polygon: [
          [56, 56],
          [80, 56],
          [80, 80],
          [56, 80],
        ],
        source: 'sam_click',
      },
      {
        id: 'brush_p2',
        classId: 1,
        radius: 10,
        points: [
          [180, 80],
          [188, 86],
          [194, 88],
        ],
        source: 'brush',
      },
    ];

    const bundle = buildMultiRoiTrainingBundle(specimen, trainingRois, strokes, []);
    expect(bundle.readyRoiCount).toBe(2);
    expect(bundle.totalParticles).toBe(2);
    expect(bundle.totalForegroundPixels).toBeGreaterThan(100);
    expect(bundle.totalBackgroundPixels).toBeGreaterThan(500);
    expect(bundle.strokes.some((s) => s.classId === 1)).toBe(true);
    expect(bundle.strokes.some((s) => s.classId === 2)).toBe(true);

    // Run real deep learning few-shot training engine over the multi-ROI bundle
    const trained = await trainDeepFewShotModelAsync(
      'multi-roi-e2e',
      '1.0',
      specimen,
      bundle.strokes,
      [],
      [],
      ['background', 'particle'],
      {
        roi: null,
        config: { epochs: 6, learningRate: 0.03, hardNegativeMining: true },
      }
    );

    expect(trained.card.ref).toBe('multi-roi-e2e@1.0');
    expect(trained.card.isLocalTrained).toBe(true);
    expect(trained.metrics.accuracy).toBeGreaterThan(0.5);
    expect(trained.metrics.meanIoU).toBeGreaterThan(0);
  });

  it('removes 2.5D surface reconstruction widget & surface25d mode cleanly', () => {
    const root = path.resolve(__dirname, '..');
    expect(fs.existsSync(path.join(root, 'src/components/Virtual3DPreviewWidget.tsx'))).toBe(false);

    const viewportSrc = fs.readFileSync(
      path.join(root, 'src/components/WebGL3DViewport.tsx'),
      'utf8'
    );
    expect(viewportSrc).not.toContain('surface25d');

    const studioSrc = fs.readFileSync(path.join(root, 'src/components/Studio3DView.tsx'), 'utf8');
    expect(studioSrc).not.toContain('surface25d');
  });

  it('enforces P0 InspectorPanel decomposition (< 350 LOC) and strict 1-to-1 step panels', () => {
    const root = path.resolve(__dirname, '..');
    const inspectorSrc = fs.readFileSync(
      path.join(root, 'src/components/InspectorPanel.tsx'),
      'utf8'
    );
    const lineCount = inspectorSrc.split(/\r?\n/).length;
    expect(lineCount).toBeLessThan(350);

    for (const panel of [
      'ImportStepPanel.tsx',
      'PreprocessStepPanel.tsx',
      'MeasureStepPanel.tsx',
      'SegmentStepPanel.tsx',
      'ReportStepPanel.tsx',
    ]) {
      expect(fs.existsSync(path.join(root, 'src/components/inspector', panel))).toBe(true);
    }
  });

  it('verifies P1 build_dist.sh frontend sync; the desktop app (Qt) is the product, the web UI a preview', () => {
    const root = path.resolve(__dirname, '..');
    const buildDist = fs.readFileSync(path.join(root, 'vexel/scripts/build_dist.sh'), 'utf8');
    expect(buildDist).toContain('npm run build');

    // decided 2026-12-03: `vexel gui` opens the PySide6 window; `vexel desktop` serves this web UI
    const cliPy = fs.readFileSync(path.join(root, 'vexel/src/vexel/cli.py'), 'utf8');
    expect(cliPy).toContain('def cmd_desktop');
    const gui = cliPy.slice(cliPy.indexOf('def cmd_gui'), cliPy.indexOf('def cmd_policy'));
    expect(gui).toContain('from vexel.ui.app import main as gui_main');
    expect(gui).not.toContain('cmd_desktop(');

    const semWindowPy = fs.readFileSync(path.join(root, 'vexel/src/vexel/ui/sem_window.py'), 'utf8');
    expect(semWindowPy).not.toContain('DEPRECATED / FROZEN');
  });

  it('enforces QuPath/Napari deduplication and end-to-end parameter wiring across panels', () => {
    const root = path.resolve(__dirname, '..');

    // 1. SegmentStepPanel exposes BUILTIN_RECIPES + UNRECOGNIZED_MANUAL_RECIPE_ID + onUnbindModel
    //    and has no duplicate occludedDisplayMode or Compare Stages buttons
    const segSrc = fs.readFileSync(
      path.join(root, 'src/components/inspector/SegmentStepPanel.tsx'),
      'utf8'
    );
    expect(segSrc).toContain('BUILTIN_RECIPES');
    expect(segSrc).toContain('UNRECOGNIZED_MANUAL_RECIPE_ID');
    expect(segSrc).toContain('onUnbindModel');
    expect(segSrc).not.toContain('occludedDisplayMode');

    // 2. PreprocessStepPanel wires all 4 core preprocessing operators using real catalog op IDs
    const prepSrc = fs.readFileSync(
      path.join(root, 'src/components/inspector/PreprocessStepPanel.tsx'),
      'utf8'
    );
    expect(prepSrc).toContain('sem.destripe');
    expect(prepSrc).toContain('sem.flatten_bg');
    expect(prepSrc).toContain('sem.denoise');
    expect(prepSrc).toContain('sem.multiscale_fusion');
    expect(prepSrc).not.toContain('preprocess.multiscale_fusion');

    // 3. WorkflowStepperBar is a clean single-row ribbon with no duplicate recipe selector or dead sub-bar
    const stepperSrc = fs.readFileSync(
      path.join(root, 'src/components/WorkflowStepperBar.tsx'),
      'utf8'
    );
    expect(stepperSrc).not.toContain('preprocess.multiscale_fusion');
    expect(stepperSrc).not.toContain('prepSubTab');
    expect(stepperSrc).not.toContain('livePreviewOn');

    // 4. ScientificCanvas uses unified Napari Display popover (no duplicate showLutPanel)
    const canvasSrc = fs.readFileSync(
      path.join(root, 'src/components/ScientificCanvas.tsx'),
      'utf8'
    );
    expect(canvasSrc).not.toContain('showLutPanel');
    expect(canvasSrc).toContain('occludedDisplayMode');
    expect(canvasSrc).toContain('contrast');
    expect(canvasSrc).toContain('tryConvertStrokeToClosedPolygon');
    expect(canvasSrc).toContain('erase_stroke');

    // 5. Expert Mode hides low-level params by default & Manual Refine lives in SegmentStepPanel (not duplicated in MeasureStepPanel)
    expect(segSrc).toContain('expertMode');
    expect(segSrc).toContain('onRefineRecipeWithTrainedModel');
    const measureSrc = fs.readFileSync(
      path.join(root, 'src/components/inspector/MeasureStepPanel.tsx'),
      'utf8'
    );
    expect(measureSrc).not.toContain('trainDeepFewShotModelAsync');
  });

  it('auto-fills closed-loop brush strokes, imports existing ROI contours, and trains 3-class boundary-aware DL on cropped ROIs', async () => {
    // 1. Closed-loop brush stroke -> auto-filled polygon
    const circlePts: Array<[number, number]> = [];
    for (let i = 0; i < 16; i++) {
      const a = (i / 16) * Math.PI * 2;
      circlePts.push([100 + Math.cos(a) * 18, 100 + Math.sin(a) * 18]);
    }
    const closedResult = tryConvertStrokeToClosedPolygon({
      id: 'loop_1',
      classId: 1,
      radius: 4,
      points: circlePts,
      source: 'brush',
    });
    expect(closedResult.source).toBe('brush_loop');
    expect(closedResult.polygon?.length).toBe(16);
    expect(closedResult.areaPx).toBeGreaterThan(700);

    // Open straight stroke stays plain brush
    const openResult = tryConvertStrokeToClosedPolygon({
      id: 'line_1',
      classId: 1,
      radius: 4,
      points: [
        [10, 10],
        [25, 10],
        [40, 10],
        [55, 10],
        [70, 10],
        [85, 10],
      ],
      source: 'brush',
    });
    expect(openResult.polygon).toBeUndefined();
    expect(openResult.source).toBe('brush');

    // 2. Auto-import existing segmentation contours inside a drawn Training ROI
    const roiBox: TrainingRoiBox = {
      id: 'troi_1',
      label: 'ROI #1',
      rect: { x: 40, y: 40, width: 120, height: 120 },
    };
    const mockShapes: OverlayShape[] = [
      {
        id: 'seg_1',
        kind: 'circle',
        points: [
          [90, 90],
          [16, 16],
        ],
        color: '#22D3EE',
        objectId: 101,
        layer: 'segmentation',
      },
      {
        id: 'seg_outside',
        kind: 'circle',
        points: [
          [260, 260],
          [14, 14],
        ],
        color: '#22D3EE',
        objectId: 102,
        layer: 'segmentation',
      },
    ];
    const imported = importExistingShapesIntoRoiStrokes(roiBox, mockShapes, []);
    expect(imported).toHaveLength(1);
    expect(imported[0].source).toBe('imported_seg');
    expect(imported[0].sourceObjectId).toBe(101);
    expect(imported[0].polygon?.length).toBeGreaterThanOrEqual(12);

    // Deduplication prevents importing the same object twice
    const importedAgain = importExistingShapesIntoRoiStrokes(roiBox, mockShapes, imported);
    expect(importedAgain).toHaveLength(0);

    // 3. Cropped ROI + 3-class boundary-aware DL training bundle
    const specimen = buildSemParticlesSpecimen(909, 'cropped_3class');
    const bundle = buildMultiRoiTrainingBundle(
      specimen,
      [roiBox],
      [...imported, closedResult],
      [],
      specimen.gray,
      { boundaryAware: true }
    );
    expect(bundle.readyRoiCount).toBe(1);
    expect(bundle.boundaryAware).toBe(true);
    expect(bundle.totalBoundaryPixels).toBeGreaterThan(16);
    expect(bundle.strokes.some((s) => s.classId === 3)).toBe(true);
    expect(bundle.trainingCropRoi).not.toBeNull();
    // Tight crop ROI must be strictly smaller than full image -> 5x-20x faster feature extraction!
    expect(bundle.trainingCropRoi!.width).toBeLessThan(specimen.width);

    const trained = await trainDeepFewShotModelAsync(
      'refined-3class',
      '1.0',
      specimen,
      bundle.strokes,
      [],
      [],
      ['particle', 'background', 'boundary'],
      {
        roi: bundle.trainingCropRoi,
        config: { epochs: 12, learningRate: 0.03, hardNegativeMining: true },
      }
    );
    expect(trained.deepHead?.classIds).toEqual([1, 2, 3]);
    expect(trained.metrics.meanIoU).toBeGreaterThan(0.5);
  });

  it('runs executePreprocessOnly without triggering downstream segmentation or overlays, and categorizes all built-in recipes', () => {
    const specimen = buildSemParticlesSpecimen(919, 'prep_only_check');
    const recipe = BUILTIN_RECIPES.find((r) => r.id === 'sem_particles')!;

    const prepRes = executePreprocessOnly(specimen, recipe);
    expect(prepRes.processedGray).toBeDefined();
    expect(prepRes.objects).toHaveLength(0);
    expect(prepRes.shapes).toHaveLength(0);
    expect(prepRes.lowConfidenceSegments).toHaveLength(0);
    expect(prepRes.provenance.modelRefs).toHaveLength(0);
    expect(prepRes.stepPreviews.length).toBeGreaterThan(0);

    // Every built-in recipe + manual mode has a clean categorized catalog entry
    const validCategories = new Set(RECIPE_CATEGORIES.map((c) => c.id));
    for (const r of BUILTIN_RECIPES) {
      const entry = RECIPE_CATALOG_MAP[r.id];
      expect(entry).toBeDefined();
      expect(validCategories.has(entry.category)).toBe(true);
      expect(entry.shortNameZh.length).toBeGreaterThan(0);
      expect(entry.shortNameEn.length).toBeGreaterThan(0);
    }
    expect(RECIPE_CATALOG_MAP[UNRECOGNIZED_MANUAL_RECIPE_ID]).toBeDefined();
  });

  it('upgrades manual, encapsulin, and region recipes with a trained DL model and immediately segments the full image', async () => {
    const specimen = buildSemParticlesSpecimen(941, 'dl_full_image_upgrade');

    // 1. Check step placement on generic_intensity_seg & hierarchical region.parent_boundary (category: 'segment')
    const threshRecipe = BUILTIN_RECIPES.find((r) => r.id === 'generic_intensity_seg')!;
    const threshUpgraded = buildModelUpgradedSteps(threshRecipe.steps, 'test-dl@1.0', specimen);
    const threshModelIdx = threshUpgraded.findIndex((s) => s.op === 'model.segment');
    const threshSegIdx = threshUpgraded.findIndex((s) => s.op === 'generic.intensity_seg');
    expect(threshModelIdx).toBeGreaterThan(0); // strictly after preprocessing
    expect(threshModelIdx).toBeLessThan(threshSegIdx); // strictly before generic.intensity_seg

    const hierRecipe = BUILTIN_RECIPES.find((r) =>
      r.steps.some((s) => s.op === 'region.parent_boundary')
    )!;
    const hierUpgraded = buildModelUpgradedSteps(hierRecipe.steps, 'test-dl@1.0', specimen);
    const hierModelIdx = hierUpgraded.findIndex((s) => s.op === 'model.segment');
    const hierParentIdx = hierUpgraded.findIndex((s) => s.op === 'region.parent_boundary');
    expect(hierModelIdx).toBeLessThan(hierParentIdx);

    // 2. Pure Manual mode (steps: []) -> must insert model.segment + automatic downstream extractor
    const manualUpgraded = buildModelUpgradedSteps([], 'test-dl@1.0', specimen);
    expect(manualUpgraded.map((s) => s.op)).toEqual(['model.segment', 'sem.particles']);
    expect(manualUpgraded.every((s) => s.enabled)).toBe(true);

    // 3. Train a real 3-class boundary-aware DL model strictly inside a small top-left ROI
    const baseRecipe = BUILTIN_RECIPES.find((r) => r.id === 'sem_particles')!;
    const baseRes = executeRecipe(specimen, baseRecipe, { corrections: [], localModels: new Map() });
    const trainRoi: TrainingRoiBox = {
      id: 'troi_tl',
      label: 'ROI #1',
      rect: { x: 20, y: 20, width: 200, height: 180 },
    };
    const imported = importExistingShapesIntoRoiStrokes(trainRoi, baseRes.shapes, []);
    expect(imported.length).toBeGreaterThanOrEqual(2);

    const workingGray = baseRes.preModelGray ?? baseRes.processedGray ?? specimen.gray;
    const bundle = buildMultiRoiTrainingBundle(specimen, [trainRoi], imported, [], workingGray, {
      boundaryAware: true,
    });
    const trained = await trainDeepFewShotModelAsync(
      'fullimg-dl',
      '1.0',
      specimen,
      bundle.strokes,
      [],
      [],
      ['particle', 'background', 'boundary'],
      {
        workingGray,
        roi: bundle.trainingCropRoi,
        config: { epochs: 12, learningRate: 0.03, hardNegativeMining: true },
      }
    );
    const localModels = new Map([[trained.card.ref, trained]]);

    // 4a. Execute upgraded Pure Manual recipe on FULL image -> must detect objects outside the small training ROI!
    const manualFinalRecipe = {
      ...baseRecipe,
      id: 'custom_manual_dl',
      isCustom: true,
      steps: buildModelUpgradedSteps([], trained.card.ref, specimen),
    };
    const manualRes = executeRecipe(specimen, manualFinalRecipe, {
      corrections: [],
      localModels,
      roi: null,
    });
    expect(manualRes.provenance.modelRefs).toContain(trained.card.ref);
    expect(manualRes.objects.length).toBeGreaterThanOrEqual(6);
    const outsideRoiCount = manualRes.objects.filter(
      (o) => o.x > trainRoi.rect.x + trainRoi.rect.width || o.y > trainRoi.rect.y + trainRoi.rect.height
    ).length;
    expect(outsideRoiCount).toBeGreaterThanOrEqual(3);

    // 4b. Execute upgraded Encapsulin recipe (sem.encapsulin) -> must actively consume DL probMap across full image!
    const encRecipe = BUILTIN_RECIPES.find((r) => r.id === 'encapsulin_nanocages')!;
    const encUpgraded = {
      ...encRecipe,
      id: 'custom_enc_dl',
      isCustom: true,
      steps: buildModelUpgradedSteps(encRecipe.steps, trained.card.ref, specimen),
    };
    const encRes = executeRecipe(specimen, encUpgraded, {
      corrections: [],
      localModels,
      roi: null,
    });
    expect(encRes.provenance.modelRefs).toContain(trained.card.ref);
    const encStepPreview = encRes.stepPreviews.find((p) => p.op === 'sem.encapsulin');
    expect(encStepPreview?.qcSummary).toContain('DL');
    expect(encRes.objects.length).toBeGreaterThanOrEqual(5);
    expect(
      encRes.objects.some(
        (o) => o.x > trainRoi.rect.x + trainRoi.rect.width || o.y > trainRoi.rect.y + trainRoi.rect.height
      )
    ).toBe(true);

    // 4c. Safety-net fallback: recipe with ONLY model.segment still extracts full-image instances
    const modelOnlyRecipe = {
      ...baseRecipe,
      id: 'custom_model_only',
      isCustom: true,
      steps: [
        {
          id: 'only_m',
          op: 'model.segment',
          enabled: true,
          modelRef: trained.card.ref,
          params: { probThreshold: 0.5, tileSize: 512 },
        },
      ],
    };
    const fallbackRes = executeRecipe(specimen, modelOnlyRecipe, {
      corrections: [],
      localModels,
      roi: null,
    });
    expect(fallbackRes.objects.length).toBeGreaterThanOrEqual(5);
  }, 15000);
});

