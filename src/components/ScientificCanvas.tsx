import { useEffect, useMemo, useRef, useState } from 'react';
import { useClickOutside } from '../hooks/useClickOutside';
import {
  AlertTriangle,
  Brush,
  Check,
  ChevronDown,
  Crop,
  Crosshair,
  Eraser,
  Eye,
  EyeOff,
  Layers,
  Loader2,
  Maximize2,
  MinusCircle,
  MousePointer2,
  MoveHorizontal,
  Play,
  PlusCircle,
  RotateCcw,
  Ruler,
  ScanSearch,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Type,
  Activity,
  Undo2,
  Wand2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  AnnotationStroke,
  ContourStyle,
  DetectionObject,
  HumanCorrection,
  Lang,
  LowConfidenceSegment,
  ManualMeasurement,
  OccludedDisplayMode,
  OverlayShape,
  PromptPoint,
  RefinedBoundaryProposal,
  RoiRect,
  RunResult,
  Specimen,
  StepPreview,
  ToolMode,
  TrainingRoiBox,
  UnifiedRecipe,
} from '../types/vexel';
import {
  AUTO_CROP_STEP_ID,
  computeSegmentedResultsBoundingBox,
  RAW_SOURCE_STEP_ID,
} from '../engine/operators';
import { smoothPixelContour } from '../engine/contourTrace';
import { analyzeLineProfileLayers } from '../engine/curvedLayerEnhance';
import {
  pointInPolygon,
  refineSegmentBoundary,
  runPromptSegmentation,
  segmentObjectAtPoint,
  type SmartSegmentResult,
} from '../engine/mlRuntime';
import { snapManualLineToScaleBar, snapSinglePointToScaleBarEdge } from '../engine/samples';
import { deterministicInstanceColor, type OverlayStyleMode } from '../engine/uiPreferences';
import {
  MASK_FILL_ALPHA,
  assignNeighborDistinctColors,
  colorWithAlpha,
  getObjectClassMeta,
  summarizeObjectClasses,
} from '../engine/instanceColors';
import { drawAnchoredScaleBar, drawTrainingRoiOverlays } from './canvas/canvasOverlays';
import { tryConvertStrokeToClosedPolygon } from '../engine/roiTraining';
import { WorkflowStageCompareView } from './WorkflowStageCompareView';
import { t } from '../i18n/strings';

interface ScientificCanvasProps {
  specimen: Specimen;
  result: RunResult | null;
  lang: Lang;
  darkMode?: boolean;
  activeRecipe: UnifiedRecipe;
  importInspecting?: boolean;
  pendingCropDraft?: { cropPx: number; barPosition: 'bottom' | 'top' | 'none' };
  manualCalLine?: { p1: [number, number]; p2: [number, number]; lengthPx: number; snapped?: boolean } | null;
  onSetManualCalLine?: (line: { p1: [number, number]; p2: [number, number]; lengthPx: number; snapped?: boolean } | null) => void;
  onConfirmInfoBarCrop?: (cropPx: number, barPosition: 'bottom' | 'top' | 'none') => void;
  onConfirmCalibration?: () => void;
  onRunActiveWorkflow?: () => void;
  selectedStepId: string | null;
  selectedObjectId: number | null;
  onSelectObject: (id: number | null) => void;
  toolMode: ToolMode;
  onChangeToolMode: (mode: ToolMode) => void;
  roi: RoiRect | null;
  onChangeRoi: (roi: RoiRect | null) => void;
  trainingRois?: TrainingRoiBox[];
  activeTrainingRoiId?: string | null;
  onAddTrainingRoi?: (rect: RoiRect) => void;
  showLowConfHighlight: boolean;
  onToggleLowConfHighlight: () => void;
  lowConfThreshold: number;
  occludedDisplayMode: OccludedDisplayMode;
  onChangeOccludedDisplayMode: (mode: OccludedDisplayMode) => void;
  dismissedLowConfIds: string[];
  onDismissLowConfSegment: (segId: string) => void;
  activeCorrectionSegId: string | null;
  onTriggerLowConfCorrection: (seg: LowConfidenceSegment | null) => void;
  onAddCorrection: (corr: Omit<HumanCorrection, 'id' | 'timestamp'>) => void;
  onApplyRefinedBoundary?: (proposal: RefinedBoundaryProposal) => void;
  strokes: AnnotationStroke[];
  onAddStroke: (stroke: AnnotationStroke) => void;
  onDeleteStroke: (id: string) => void;
  onClearStrokes: () => void;
  brushClassId: number;
  onChangeBrushClassId: (cid: number) => void;
  brushRadius: number;
  onChangeBrushRadius: (r: number) => void;
  prompts: PromptPoint[];
  onAddPrompt: (p: PromptPoint) => void;
  onDeletePrompt: (id: string) => void;
  onClearPrompts: () => void;
  measurements: ManualMeasurement[];
  onAddMeasurement: (m: ManualMeasurement) => void;
  onDeleteMeasurement: (id: string) => void;
  onClearMeasurements: () => void;
  onRegisterSnapshot?: (fn: () => string | undefined) => void;
  selectedObjectIds?: number[];
  onToggleSelectObject?: (id: number, multi: boolean) => void;
  overlayStyleMode?: OverlayStyleMode;
  classificationEnabled?: boolean;
  wheelThresholdMode?: boolean;
  onToggleWheelThresholdMode?: () => void;
  onThresholdWheel?: (steps: number, fine: boolean) => void;
  onOpacityWheel?: (steps: number) => void;
  splitCompareOn?: boolean;
  peekOriginal?: boolean;
  externalShowOverlay?: boolean;
  externalOverlayOpacity?: number;
  hudMessage?: string | null;
  compareStagesOn?: boolean;
  onToggleCompareStages?: () => void;
  compareLeftStageId?: string;
  compareRightStageId?: string;
  onChangeCompareLeftStageId?: (id: string) => void;
  onChangeCompareRightStageId?: (id: string) => void;
}

const BRUSH_CLASS_COLORS: Record<number, { color: string; zh: string; en: string }> = {
  1: { color: '#06B6D4', zh: '目标前景', en: 'Foreground' },
  2: { color: '#F43F5E', zh: '背景基体', en: 'Background' },
  3: { color: '#F59E0B', zh: '缺陷/异物', en: 'Defect/Class 3' },
};

export function ScientificCanvas({
  specimen,
  result,
  lang,
  darkMode = true,
  activeRecipe,
  importInspecting = false,
  pendingCropDraft,
  manualCalLine = null,
  onSetManualCalLine,
  onConfirmInfoBarCrop,
  onConfirmCalibration,
  onRunActiveWorkflow,
  selectedStepId,
  selectedObjectId,
  onSelectObject,
  toolMode,
  onChangeToolMode,
  roi,
  onChangeRoi,
  trainingRois = [],
  activeTrainingRoiId = null,
  onAddTrainingRoi,
  showLowConfHighlight,
  onToggleLowConfHighlight,
  lowConfThreshold,
  occludedDisplayMode,
  onChangeOccludedDisplayMode,
  dismissedLowConfIds,
  onDismissLowConfSegment,
  activeCorrectionSegId,
  onTriggerLowConfCorrection,
  onAddCorrection,
  onApplyRefinedBoundary,
  strokes,
  onAddStroke,
  onDeleteStroke,
  onClearStrokes,
  brushClassId,
  onChangeBrushClassId,
  brushRadius,
  onChangeBrushRadius,
  prompts,
  onAddPrompt,
  onDeletePrompt,
  onClearPrompts,
  measurements,
  onAddMeasurement,
  onDeleteMeasurement,
  onClearMeasurements,
  onRegisterSnapshot,
  selectedObjectIds,
  onToggleSelectObject,
  overlayStyleMode = 'fill',
  classificationEnabled = false,
  wheelThresholdMode = false,
  onToggleWheelThresholdMode,
  onThresholdWheel,
  onOpacityWheel,
  splitCompareOn = false,
  peekOriginal = false,
  externalShowOverlay,
  externalOverlayOpacity,
  hudMessage = null,
  compareStagesOn,
  onToggleCompareStages,
  compareLeftStageId,
  compareRightStageId,
  onChangeCompareLeftStageId,
  onChangeCompareRightStageId,
}: ScientificCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const [internalCompareStagesOn, setInternalCompareStagesOn] = useState(false);
  const [internalLeftStageId, setInternalLeftStageId] = useState<string>(RAW_SOURCE_STEP_ID);
  const [internalRightStageId, setInternalRightStageId] = useState<string>('');
  const effectiveCompareStagesOn =
    compareStagesOn !== undefined ? compareStagesOn : internalCompareStagesOn;
  const effectiveLeftStageId =
    compareLeftStageId !== undefined ? compareLeftStageId : internalLeftStageId;
  const effectiveRightStageId =
    compareRightStageId !== undefined ? compareRightStageId : internalRightStageId;
  const toggleCompareStages = () => {
    if (onToggleCompareStages) onToggleCompareStages();
    else setInternalCompareStagesOn((v) => !v);
  };
  const setLeftStageId = (id: string) => {
    if (onChangeCompareLeftStageId) onChangeCompareLeftStageId(id);
    else setInternalLeftStageId(id);
  };
  const setRightStageId = (id: string) => {
    if (onChangeCompareRightStageId) onChangeCompareRightStageId(id);
    else setInternalRightStageId(id);
  };

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [contrast, setContrast] = useState(1);
  const [brightness, setBrightness] = useState(0);
  const [showFluo, setShowFluo] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [showOverlayLabels, setShowOverlayLabels] = useState(false);
  const [showOverlayFill, setShowOverlayFill] = useState(() => overlayStyleMode !== 'outline');
  const [contourStyle, setContourStyle] = useState<ContourStyle>('exact');
  const [overlayOpacity, setOverlayOpacity] = useState(0.9);
  const [maskFillOpacity, setMaskFillOpacity] = useState(MASK_FILL_ALPHA);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const draggingSplitRef = useRef(false);
  const [showOverlayPanel, setShowOverlayPanel] = useState(false);
  const [showMarksPanel, setShowMarksPanel] = useState(false);

  useEffect(() => {
    if (externalShowOverlay !== undefined) setShowOverlay(externalShowOverlay);
  }, [externalShowOverlay]);

  useEffect(() => {
    if (externalOverlayOpacity !== undefined) setOverlayOpacity(externalOverlayOpacity);
  }, [externalOverlayOpacity]);

  useEffect(() => {
    setShowOverlayFill(overlayStyleMode === 'fill' || overlayStyleMode === 'pseudocolor');
  }, [overlayStyleMode]);

  const rawCompareCanvas = useMemo(() => {
    const off = document.createElement('canvas');
    off.width = specimen.width;
    off.height = specimen.height;
    const octx = off.getContext('2d');
    if (octx) {
      octx.putImageData(
        new ImageData(new Uint8ClampedArray(specimen.rgba), specimen.width, specimen.height),
        0,
        0
      );
    }
    return off;
  }, [specimen.rgba, specimen.width, specimen.height]);

  const objectById = useMemo(() => {
    const map = new Map<number, DetectionObject>();
    if (result) {
      for (const obj of result.objects) map.set(obj.id, obj);
    }
    return map;
  }, [result]);

  const neighborColorMap = useMemo(
    () => assignNeighborDistinctColors(result?.shapes ?? []),
    [result?.shapes]
  );

  const classLegend = useMemo(
    () => (classificationEnabled && result ? summarizeObjectClasses(result.objects) : []),
    [classificationEnabled, result]
  );

  const marksBtnRef = useRef<HTMLButtonElement>(null);
  const overlayBtnRef = useRef<HTMLButtonElement>(null);
  const marksPopoverRef = useRef<HTMLDivElement>(null);
  const overlayPopoverRef = useRef<HTMLDivElement>(null);
  const correctionBarRef = useRef<HTMLDivElement>(null);

  useClickOutside(
    showMarksPanel || showOverlayPanel,
    [marksBtnRef, overlayBtnRef, marksPopoverRef, overlayPopoverRef],
    () => {
      setShowMarksPanel(false);
      setShowOverlayPanel(false);
    }
  );

  useClickOutside(
    Boolean(activeCorrectionSegId),
    [correctionBarRef, containerRef],
    () => onTriggerLowConfCorrection(null)
  );

  const [cursorInfo, setCursorInfo] = useState<{ x: number; y: number; intensity: number } | null>(null);
  const [hoveredLowConfId, setHoveredLowConfId] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef<{ clientX: number; clientY: number; panX: number; panY: number } | null>(null);
  const [activeDragLine, setActiveDragLine] = useState<{ p1: [number, number]; p2: [number, number] } | null>(null);
  const [liveCalSnap, setLiveCalSnap] = useState<{
    p1: [number, number];
    p2: [number, number];
    lengthPx: number;
    startSnapped?: boolean;
    endSnapped?: boolean;
  } | null>(null);
  const [hoverCalSnap, setHoverCalSnap] = useState<{ point: [number, number] } | null>(null);
  const calStartSnappedRef = useRef(false);
  const [activeDragRoi, setActiveDragRoi] = useState<{ p1: [number, number]; p2: [number, number] } | null>(null);
  const activeStrokeRef = useRef<AnnotationStroke | null>(null);
  const [liveStroke, setLiveStroke] = useState<AnnotationStroke | null>(null);
  const [brushAutoFill, setBrushAutoFill] = useState(true);
  const [hoveredEraseStrokeId, setHoveredEraseStrokeId] = useState<string | null>(null);
  const [samSensitivity, setSamSensitivity] = useState(1.0);
  const samSensitivityRef = useRef<number>(1.0);
  const [sensWheelFlash, setSensWheelFlash] = useState(false);
  const sensFlashTimerRef = useRef<number | null>(null);
  const lastHoverImgPtRef = useRef<[number, number] | null>(null);
  const middleSensDragRef = useRef<{
    startY: number;
    startSens: number;
    anchorPt: [number, number];
    moved: boolean;
  } | null>(null);
  const [hoverSegPreview, setHoverSegPreview] = useState<SmartSegmentResult | null>(null);
  const lastHoverSegTimeRef = useRef<number>(0);
  const [hoveredRefineProposal, setHoveredRefineProposal] =
    useState<RefinedBoundaryProposal | null>(null);
  const [lockedRefineProposal, setLockedRefineProposal] =
    useState<RefinedBoundaryProposal | null>(null);
  const refineCacheRef = useRef<Map<string, RefinedBoundaryProposal | null>>(new Map());
  const activeRefineProposal = lockedRefineProposal ?? hoveredRefineProposal;

  useEffect(() => {
    samSensitivityRef.current = samSensitivity;
  }, [samSensitivity]);

  useEffect(() => {
    return () => {
      if (sensFlashTimerRef.current !== null) {
        window.clearTimeout(sensFlashTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (toolMode !== 'smart_gt' && toolMode !== 'measure_object') {
      setHoverSegPreview(null);
      lastHoverImgPtRef.current = null;
      middleSensDragRef.current = null;
    }
    if (toolMode !== 'boundary_refine') {
      setHoveredRefineProposal(null);
      setLockedRefineProposal(null);
    }
    if (toolMode !== 'calibrate_line') {
      setHoverCalSnap(null);
    }
  }, [toolMode, specimen.id]);

  useEffect(() => {
    refineCacheRef.current.clear();
    setHoveredRefineProposal(null);
    setLockedRefineProposal(null);
  }, [specimen.id, result?.resultDigest]);

  const isRawSource = selectedStepId === RAW_SOURCE_STEP_ID;
  const isCropPreview = selectedStepId === AUTO_CROP_STEP_ID;

  const activePreview: StepPreview | null = useMemo(() => {
    if (!selectedStepId || isRawSource || !result) return null;
    return result.stepPreviews.find((p) => p.stepId === selectedStepId) ?? null;
  }, [selectedStepId, isRawSource, result]);

  const segmentedResultsRoi = useMemo(
    () => computeSegmentedResultsBoundingBox(result, specimen, 0.1),
    [result, specimen]
  );

  // Display dimensions:
  // - On "0. Original Image": show full uncropped original image (including info bar if present)
  // - On "1. Data Bar Crop" and downstream steps: show clean cropped working FOV
  const hasBuiltInBarCrop = Boolean(
    specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
  );
  const viewWidth =
    isRawSource && specimen.rawRgba && specimen.rawWidth ? specimen.rawWidth : specimen.width;
  const viewHeight =
    isRawSource && specimen.rawRgba && specimen.rawHeight
      ? specimen.rawHeight
      : !isRawSource && hasBuiltInBarCrop
      ? specimen.calibration.cropRows!
      : specimen.height;

  // Grayscale buffer matching exact displayed viewWidth x viewHeight for magnetic scale-bar snapping
  const calibrationGray = useMemo(() => {
    if (isRawSource && specimen.rawRgba && specimen.rawWidth && specimen.rawHeight) {
      const len = specimen.rawWidth * specimen.rawHeight;
      const g = new Float32Array(len);
      const raw = specimen.rawRgba;
      for (let i = 0; i < len; i++) {
        g[i] = 0.299 * raw[i * 4] + 0.587 * raw[i * 4 + 1] + 0.114 * raw[i * 4 + 2];
      }
      return g;
    }
    return specimen.gray;
  }, [isRawSource, specimen.rawRgba, specimen.rawWidth, specimen.rawHeight, specimen.gray]);

  // Locate the selected fibre object and its fitted centerline segment for animated highlight
  const selectedFiberAxis = useMemo(() => {
    if (selectedObjectId === null || !result) return null;
    const obj = result.objects.find((o) => o.id === selectedObjectId && o.kind === 'fibre');
    if (!obj) return null;
    const axisShape = result.shapes.find(
      (s) => s.id === `fib_axis_${obj.id}` && s.points.length >= 2
    );
    if (!axisShape) return null;
    return {
      obj,
      start: axisShape.points[0] as [number, number],
      end: axisShape.points[axisShape.points.length - 1] as [number, number],
    };
  }, [selectedObjectId, result]);

  const fiberAnimStartRef = useRef<number>(0);
  useEffect(() => {
    if (selectedFiberAxis) {
      fiberAnimStartRef.current = performance.now();
    }
  }, [selectedFiberAxis?.obj.id, result?.resultDigest]);

  // Active processed grayscale image reflecting strict step-to-step image propagation
  const effectiveGray: Float32Array | undefined = useMemo(() => {
    if (isRawSource || isCropPreview || showFluo) return undefined;
    if (activePreview?.gray) return activePreview.gray;
    const previews = result?.stepPreviews;
    if (previews && previews.length > 0) {
      for (let i = previews.length - 1; i >= 0; i--) {
        if (previews[i].gray) return previews[i].gray;
      }
    }
    return result?.processedGray;
  }, [isRawSource, isCropPreview, showFluo, activePreview, result]);

  // Low-contrast segments (strictly exclude per-object rectangular boxes "目标 #xx"; only retain layer/blind-zone highlights)
  const visibleLowConfSegments = useMemo(() => {
    if (!result?.lowConfidenceSegments) return [];
    const dismissedSet = new Set(dismissedLowConfIds);
    return result.lowConfidenceSegments.filter(
      (seg) =>
        seg.kind !== 'object' &&
        seg.confidence < lowConfThreshold &&
        !dismissedSet.has(seg.id)
    );
  }, [result, lowConfThreshold, dismissedLowConfIds]);

  const activeCorrectionSeg = useMemo(() => {
    if (!activeCorrectionSegId) return null;
    return (
      visibleLowConfSegments.find((s) => s.id === activeCorrectionSegId) ??
      result?.lowConfidenceSegments?.find((s) => s.id === activeCorrectionSegId) ??
      null
    );
  }, [activeCorrectionSegId, visibleLowConfSegments, result]);

  const occludedCount = useMemo(
    () => result?.objects.filter((o) => !o.excluded && o.occluded).length ?? 0,
    [result]
  );

  // Run real SAM-style click-prompt segmentation on the processed image (scoped to ROI when active)
  const promptContours = useMemo(() => {
    if (prompts.length === 0) return [];
    return runPromptSegmentation(
      effectiveGray ?? specimen.gray,
      specimen.width,
      specimen.height,
      prompts,
      specimen.calibration.cropRows,
      roi,
      specimen.calibration.pixelSize,
      specimen.calibration.spaceUnit,
      samSensitivity
    );
  }, [specimen, effectiveGray, prompts, roi, samSensitivity]);

  // Cached SAM boundary refinement helper for any visible segmented shape
  const computeRefineForShape = (
    shape: OverlayShape,
    obj: DetectionObject | undefined
  ): RefinedBoundaryProposal | null => {
    const cacheKey = `${shape.id}_${samSensitivity.toFixed(1)}_${result?.resultDigest ?? ''}`;
    if (refineCacheRef.current.has(cacheKey)) {
      return refineCacheRef.current.get(cacheKey) ?? null;
    }
    const segGray = effectiveGray ?? (showFluo && specimen.fluoGray ? specimen.fluoGray : specimen.gray);
    const proposal = refineSegmentBoundary(segGray, specimen.width, specimen.height, shape, obj, {
      cropRows: specimen.calibration.cropRows,
      roi,
      pixelSize: specimen.calibration.pixelSize,
      spaceUnit: specimen.calibration.spaceUnit,
      sensitivity: samSensitivity,
    });
    refineCacheRef.current.set(cacheKey, proposal);
    return proposal;
  };

  // Hit-test visible, non-excluded segmented objects under cursor (smallest area wins)
  const findSegmentAtPoint = (
    ix: number,
    iy: number
  ): { shape: OverlayShape; obj: DetectionObject | undefined } | null => {
    if (!result) return null;
    const objMap = new Map<number, DetectionObject>();
    for (const o of result.objects) objMap.set(o.id, o);

    let best: { shape: OverlayShape; obj: DetectionObject | undefined; area: number } | null = null;
    for (const s of result.shapes) {
      if (s.objectId === undefined) continue;
      if (s.layer === 'roi' || s.layer === 'manual' || s.layer === 'flags') continue;
      if (s.kind !== 'polygon' && s.kind !== 'circle' && s.kind !== 'box') continue;
      const obj = objMap.get(s.objectId);
      if (obj?.excluded) continue;
      const isOccluded = Boolean(s.occluded || obj?.occluded);
      if (isOccluded && occludedDisplayMode === 'hide') continue;

      let hit = false;
      let area = Infinity;
      if (s.kind === 'polygon' && s.points.length >= 3) {
        if (pointInPolygon(ix, iy, s.points, s.holes)) {
          hit = true;
          let minX = Infinity,
            minY = Infinity,
            maxX = -Infinity,
            maxY = -Infinity;
          for (const [px, py] of s.points) {
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
          }
          area = Math.max(1, (maxX - minX) * (maxY - minY));
        }
      } else if (s.kind === 'circle' && s.points.length >= 2) {
        const [cx, cy] = s.points[0];
        const rx = Math.max(2, s.points[1][0]);
        if (Math.hypot(ix - cx, iy - cy) <= rx + 3 / zoom) {
          hit = true;
          area = Math.PI * rx * rx;
        }
      } else if (s.kind === 'box' && s.points.length >= 2) {
        const [x0, y0] = s.points[0];
        const [x1, y1] = s.points[1];
        const minX = Math.min(x0, x1);
        const maxX = Math.max(x0, x1);
        const minY = Math.min(y0, y1);
        const maxY = Math.max(y0, y1);
        if (ix >= minX && ix <= maxX && iy >= minY && iy <= maxY) {
          hit = true;
          area = Math.max(1, (maxX - minX) * (maxY - minY));
        }
      }

      if (hit && (!best || area < best.area)) {
        best = { shape: s, obj, area };
      }
    }
    if (best) return { shape: best.shape, obj: best.obj };

    // Fallback: centroid proximity for very small segments
    let nearest: { shape: OverlayShape; obj: DetectionObject; dist: number } | null = null;
    const maxDist = 14 / zoom;
    for (const o of result.objects) {
      if (o.excluded || (o.occluded && occludedDisplayMode === 'hide')) continue;
      const d = Math.hypot(o.x - ix, o.y - iy);
      if (d <= maxDist && (!nearest || d < nearest.dist)) {
        const shape = result.shapes.find(
          (s) =>
            s.objectId === o.id &&
            s.layer !== 'roi' &&
            s.layer !== 'manual' &&
            s.layer !== 'flags' &&
            (s.kind === 'polygon' || s.kind === 'circle' || s.kind === 'box')
        );
        if (shape) nearest = { shape, obj: o, dist: d };
      }
    }
    return nearest ? { shape: nearest.shape, obj: nearest.obj } : null;
  };

  const handleConfirmBoundaryRefine = (proposal: RefinedBoundaryProposal) => {
    onApplyRefinedBoundary?.(proposal);
    refineCacheRef.current.clear();
    setLockedRefineProposal(null);
    setHoveredRefineProposal(null);
  };

  // Live recomputation of locked segment preview when sensitivity slider changes
  useEffect(() => {
    if (toolMode !== 'boundary_refine' || !lockedRefineProposal || !result) return;
    const shape = result.shapes.find((s) => s.id === lockedRefineProposal.shapeId);
    if (!shape) return;
    const obj = result.objects.find((o) => o.id === lockedRefineProposal.objectId);
    const updated = computeRefineForShape(shape, obj);
    if (updated) setLockedRefineProposal(updated);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [samSensitivity]);

  // Keyboard confirmation (Enter = Apply, Escape = Cancel active stroke/drag & exit manual drawing tool)
  useEffect(() => {
    if (toolMode === 'pan') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        if (toolMode === 'boundary_refine' && lockedRefineProposal) {
          setLockedRefineProposal(null);
          return;
        }
        // Cancel any in-progress stroke / drag cleanly before exiting manual drawing mode
        activeStrokeRef.current = null;
        setLiveStroke(null);
        setActiveDragLine(null);
        setActiveDragRoi(null);
        setLiveCalSnap(null);
        setHoverCalSnap(null);
        setHoverSegPreview(null);
        setHoveredEraseStrokeId(null);
        setHoveredRefineProposal(null);
        setIsDragging(false);
        dragStartRef.current = null;
        onChangeToolMode('pan');
      } else if (toolMode === 'boundary_refine' && e.key === 'Enter' && activeRefineProposal) {
        e.preventDefault();
        handleConfirmBoundaryRefine(activeRefineProposal);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toolMode, lockedRefineProposal, hoveredRefineProposal]);

  // Always clear in-progress stroke/drag buffers whenever exiting back to pan mode
  useEffect(() => {
    if (toolMode !== 'pan') return;
    activeStrokeRef.current = null;
    setLiveStroke(null);
    setActiveDragLine(null);
    setActiveDragRoi(null);
    setLiveCalSnap(null);
    setHoverCalSnap(null);
    setHoverSegPreview(null);
    setHoveredEraseStrokeId(null);
    setIsDragging(false);
    dragStartRef.current = null;
  }, [toolMode]);

  // Precompute lightly smoothed contours on demand so toggling Exact <-> Smooth is instant (0 ms)
  const smoothedShapeContours = useMemo(() => {
    if (contourStyle !== 'smooth' || !result) return null;
    const map = new Map<
      string,
      { points: Array<[number, number]>; holes?: Array<Array<[number, number]>> }
    >();
    for (const s of result.shapes) {
      if (s.kind === 'polygon' && s.points.length >= 3 && s.layer !== 'roi' && !s.id.startsWith('ml_')) {
        map.set(s.id, {
          points: smoothPixelContour(s.points),
          holes: s.holes?.map((h) => smoothPixelContour(h)),
        });
      }
    }
    return map;
  }, [contourStyle, result]);

  const displayedPromptContours = useMemo(() => {
    if (contourStyle !== 'smooth') return promptContours;
    return promptContours.map((p) => ({
      ...p,
      points: smoothPixelContour(p.points),
      holes: p.holes.map((h) => smoothPixelContour(h)),
    }));
  }, [contourStyle, promptContours]);

  // Fit specimen into viewport whenever specimen changes
  const fitToView = () => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pad = 36;
    const scaleX = (rect.width - pad * 2) / viewWidth;
    const scaleY = (rect.height - pad * 2) / viewHeight;
    const z = Math.max(0.25, Math.min(4, Math.min(scaleX, scaleY)));
    setZoom(Number(z.toFixed(3)));
    setPan({ x: 0, y: 0 });
  };

  useEffect(() => {
    setShowFluo(false);
    const id = requestAnimationFrame(() => fitToView());
    return () => cancelAnimationFrame(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [specimen.id]);

  // Build offscreen base image with LUT brightness/contrast + step gray / probability heatmap
  const baseImageCanvas = useMemo(() => {
    const off = document.createElement('canvas');
    off.width = viewWidth;
    off.height = viewHeight;
    const ctx = off.getContext('2d')!;
    const out = ctx.createImageData(viewWidth, viewHeight);
    const dst = out.data;

    const useRawUpload = isRawSource && Boolean(specimen.rawRgba && specimen.rawWidth && specimen.rawHeight);
    const previewGray = !isRawSource && !isCropPreview && !showFluo ? effectiveGray : undefined;
    const probMap = !isRawSource && !isCropPreview ? activePreview?.probMap : undefined;
    const srcRgba = useRawUpload
      ? specimen.rawRgba!
      : showFluo && specimen.fluoRgba
      ? specimen.fluoRgba
      : specimen.rgba;

    const n = viewWidth * viewHeight;
    for (let i = 0; i < n; i++) {
      let r: number;
      let g: number;
      let b: number;
      if (previewGray) {
        const v = previewGray[i];
        r = v;
        g = v;
        b = v;
      } else {
        r = srcRgba[i * 4];
        g = srcRgba[i * 4 + 1];
        b = srcRgba[i * 4 + 2];
      }

      // Apply linear LUT windowing (brightness/contrast)
      r = (r - 128) * contrast + 128 + brightness;
      g = (g - 128) * contrast + 128 + brightness;
      b = (b - 128) * contrast + 128 + brightness;

      // Blend probability heatmap if previewing a Trained Model step
      if (probMap) {
        const p = probMap[i];
        if (p > 0.15) {
          const alpha = Math.min(0.68, (p - 0.15) * 0.85);
          // Cyan-to-Amber scientific probability ramp
          const hr = p > 0.65 ? 245 : 6;
          const hg = p > 0.65 ? 158 : 182;
          const hb = p > 0.65 ? 11 : 212;
          r = r * (1 - alpha) + hr * alpha;
          g = g * (1 - alpha) + hg * alpha;
          b = b * (1 - alpha) + hb * alpha;
        }
      }

      dst[i * 4] = r < 0 ? 0 : r > 255 ? 255 : r;
      dst[i * 4 + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
      dst[i * 4 + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      dst[i * 4 + 3] = 255;
    }

    ctx.putImageData(out, 0, 0);
    return off;
  }, [specimen, effectiveGray, activePreview, isRawSource, isCropPreview, viewWidth, viewHeight, showFluo, contrast, brightness]);

  // Helper: convert mouse event to specimen pixel coordinates
  const clientToImage = (clientX: number, clientY: number): [number, number] | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const cx = clientX - rect.left;
    const cy = clientY - rect.top;
    const originX = rect.width / 2 + pan.x - (viewWidth * zoom) / 2;
    const originY = rect.height / 2 + pan.y - (viewHeight * zoom) / 2;
    const ix = (cx - originX) / zoom;
    const iy = (cy - originY) / zoom;
    return [ix, iy];
  };

  // Render full interactive Canvas2D frame
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let rafId = 0;

    const render = (now = performance.now()) => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(1, Math.floor(rect.width));
      const ch = Math.max(1, Math.floor(rect.height));
      if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
        canvas.width = cw * dpr;
        canvas.height = ch * dpr;
      }
      const ctx = canvas.getContext('2d')!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Theme-matched laboratory stage backdrop (daylight neutral lab vs obsidian dark)
      ctx.fillStyle = darkMode ? '#070A12' : '#EEF2F6';
      ctx.fillRect(0, 0, cw, ch);

      // Subtle coordinate reference grid
      ctx.strokeStyle = darkMode ? 'rgba(148, 163, 184, 0.05)' : 'rgba(15, 23, 42, 0.055)';
      ctx.lineWidth = 1;
      for (let gx = 0; gx < cw; gx += 32) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, ch);
        ctx.stroke();
      }
      for (let gy = 0; gy < ch; gy += 32) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(cw, gy);
        ctx.stroke();
      }

      const originX = cw / 2 + pan.x - (viewWidth * zoom) / 2;
      const originY = ch / 2 + pan.y - (viewHeight * zoom) / 2;

      ctx.save();
      ctx.translate(originX, originY);
      ctx.scale(zoom, zoom);

      if (!darkMode) {
        ctx.save();
        ctx.shadowColor = 'rgba(15, 23, 42, 0.14)';
        ctx.shadowBlur = 16;
        ctx.shadowOffsetY = 3;
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, viewWidth, viewHeight);
        ctx.restore();
      }

      // Crisp pixel rendering when zoomed in
      ctx.imageSmoothingEnabled = zoom < 2;
      if (peekOriginal) {
        ctx.drawImage(rawCompareCanvas, 0, 0, viewWidth, viewHeight);
      } else {
        ctx.drawImage(baseImageCanvas, 0, 0);
      }

      // Subtle border around active frame
      ctx.strokeStyle = darkMode ? 'rgba(148, 163, 184, 0.28)' : 'rgba(15, 23, 42, 0.22)';
      ctx.lineWidth = 1 / zoom;
      ctx.strokeRect(0, 0, viewWidth, viewHeight);

      // On "0. Original Image", highlight the exact info-bar crop cut line
      if (isRawSource) {
        let cutY: number | null = null;
        let cutPx = 0;
        if (specimen.rawRgba && specimen.rawHeight && specimen.rawCroppedBarPx) {
          cutPx = specimen.rawCroppedBarPx;
          cutY =
            specimen.rawBarPosition === 'top'
              ? specimen.rawCroppedBarPx
              : specimen.rawHeight - specimen.rawCroppedBarPx;
        } else if (hasBuiltInBarCrop && specimen.calibration.cropRows) {
          cutY = specimen.calibration.cropRows;
          cutPx = specimen.height - specimen.calibration.cropRows;
        }
        if (cutY !== null && cutPx > 0) {
          ctx.save();
          ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
          if (specimen.rawBarPosition === 'top') {
            ctx.fillRect(0, 0, viewWidth, cutY);
          } else {
            ctx.fillRect(0, cutY, viewWidth, viewHeight - cutY);
          }
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)';
          ctx.lineWidth = 1.6 / zoom;
          ctx.setLineDash([6 / zoom, 4 / zoom]);
          ctx.beginPath();
          ctx.moveTo(0, cutY);
          ctx.lineTo(viewWidth, cutY);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.font = `600 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
          ctx.fillStyle = '#FBBF24';
          ctx.fillText(
            lang === 'zh'
              ? `✂ 自动裁切信息栏 (${cutPx}px)`
              : `✂ Auto-Crop Info Bar (${cutPx}px)`,
            10 / zoom,
            Math.max(14 / zoom, cutY - 6 / zoom)
          );
          ctx.restore();
        }
      }

      // 0b. Semi-auto pending info-bar crop outline (auto-circled on canvas, awaiting user confirmation!)
      if (
        !isRawSource &&
        specimen.importReport?.cropStatus === 'pending' &&
        pendingCropDraft &&
        pendingCropDraft.cropPx > 0 &&
        pendingCropDraft.barPosition !== 'none'
      ) {
        const cropH = Math.min(viewHeight - 24, Math.max(0, pendingCropDraft.cropPx));
        if (cropH > 0) {
          const isTop = pendingCropDraft.barPosition === 'top';
          const boxY = isTop ? 0 : viewHeight - cropH;
          const cutY = isTop ? cropH : viewHeight - cropH;
          ctx.save();
          // Keep tint subtle while user is manually tracing the scale bar inside the info bar
          ctx.fillStyle =
            toolMode === 'calibrate_line'
              ? 'rgba(245, 158, 11, 0.05)'
              : 'rgba(245, 158, 11, 0.14)';
          ctx.fillRect(0, boxY, viewWidth, cropH);

          // Dashed amber bounding frame outlining the detected info bar
          ctx.strokeStyle =
            toolMode === 'calibrate_line'
              ? 'rgba(245, 158, 11, 0.55)'
              : 'rgba(245, 158, 11, 0.92)';
          ctx.lineWidth = 1.8 / zoom;
          ctx.setLineDash([6 / zoom, 4 / zoom]);
          ctx.strokeRect(1 / zoom, boxY + 1 / zoom, viewWidth - 2 / zoom, cropH - 2 / zoom);

          // Stronger horizontal cut line
          ctx.strokeStyle = '#FBBF24';
          ctx.lineWidth = 2.1 / zoom;
          ctx.beginPath();
          ctx.moveTo(0, cutY);
          ctx.lineTo(viewWidth, cutY);
          ctx.stroke();
          ctx.setLineDash([]);

          // High-contrast micro-badge above/below cut line
          const labelText =
            lang === 'zh'
              ? `✂ 信息栏区域 (${isTop ? '顶部' : '底部'} ${cropH}px) · 建议先标定比例尺再裁切`
              : `✂ Info Bar (${pendingCropDraft.barPosition} ${cropH}px) · Calibrate Scale Bar Before Cropping`;
          ctx.font = `600 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(labelText).width;
          const padX = 6 / zoom;
          const badgeH = 16 / zoom;
          const badgeY = isTop
            ? Math.min(viewHeight - badgeH - 4 / zoom, cutY + 5 / zoom)
            : Math.max(4 / zoom, cutY - badgeH - 5 / zoom);
          ctx.fillStyle = 'rgba(15, 12, 6, 0.88)';
          ctx.fillRect(8 / zoom, badgeY, tw + padX * 2, badgeH);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)';
          ctx.lineWidth = 1 / zoom;
          ctx.strokeRect(8 / zoom, badgeY, tw + padX * 2, badgeH);
          ctx.fillStyle = '#FDE68A';
          ctx.fillText(labelText, 8 / zoom + padX, badgeY + 11.5 / zoom);
          ctx.restore();
        }
      }

      // 1. Quantitative analysis overlay shapes (hidden on pure "0. Original Image", "1. Data Bar Crop", or Peek Original)
      if (showOverlay && !peekOriginal && result && !isRawSource && !isCropPreview) {
        const excludedIds = new Set(result.objects.filter((o) => o.excluded).map((o) => o.id));
        const occludedIds = new Set(result.objects.filter((o) => o.occluded).map((o) => o.id));
        const selectedSet = new Set<number>(selectedObjectIds ?? []);
        if (selectedObjectId !== null) selectedSet.add(selectedObjectId);
        const hasSpotlight = selectedSet.size > 0;
        const hasFiberHighlight = Boolean(selectedFiberAxis);
        ctx.save();
        if (splitCompareOn) {
          const splitX = viewWidth * splitRatio;
          ctx.beginPath();
          ctx.rect(splitX, 0, viewWidth - splitX, viewHeight);
          ctx.clip();
        }
        ctx.globalAlpha = overlayOpacity;
        for (let shapeIdx = 0; shapeIdx < result.shapes.length; shapeIdx++) {
          const s = result.shapes[shapeIdx];
          const isExcluded = s.objectId !== undefined && excludedIds.has(s.objectId);
          const isSelected = s.objectId !== undefined && selectedSet.has(s.objectId);
          const isOccludedShape = Boolean(
            s.occluded || (s.objectId !== undefined && occludedIds.has(s.objectId))
          );

          // Option: completely hide partially occluded particles when user selects 'hide'
          if (isOccludedShape && occludedDisplayMode === 'hide') {
            continue;
          }

          // Skip static centerline for animated selected fiber (drawn with luminous path animation below)
          if (hasFiberHighlight && isSelected && s.id === `fib_axis_${selectedObjectId}`) {
            continue;
          }

          const isInstanceShape =
            (s.kind === 'polygon' || s.kind === 'circle') &&
            (s.layer === 'segmentation' || s.layer === 'flags');
          const shapeObj = s.objectId !== undefined ? objectById.get(s.objectId) : undefined;

          let shapeColor = s.color;
          let shapeFill = s.fill;
          let shapeDashed = Boolean(s.dashed);

          if (isInstanceShape) {
            if (classificationEnabled) {
              const clsMeta = getObjectClassMeta(shapeObj);
              shapeColor = clsMeta.color;
              shapeFill = colorWithAlpha(clsMeta.color, maskFillOpacity);
            } else {
              const distinctHex =
                neighborColorMap.get(s.id) ??
                (overlayStyleMode === 'pseudocolor'
                  ? deterministicInstanceColor(s.objectId ?? shapeIdx + 1)
                  : s.color);
              shapeColor = distinctHex;
              shapeFill = colorWithAlpha(distinctHex, maskFillOpacity);
              if (s.layer === 'flags') shapeDashed = false;
            }
          } else if (overlayStyleMode === 'pseudocolor' && s.layer === 'segmentation') {
            shapeColor = deterministicInstanceColor(s.objectId ?? shapeIdx + 1);
            shapeFill = colorWithAlpha(shapeColor, maskFillOpacity);
          } else if (showOverlayFill && shapeFill) {
            shapeFill = colorWithAlpha(shapeColor, maskFillOpacity);
          }

          if (isOccludedShape) {
            if (occludedDisplayMode === 'highlight') {
              if (classificationEnabled) {
                shapeColor = '#C084FC';
                shapeFill = colorWithAlpha('#C084FC', maskFillOpacity);
              }
              shapeDashed = true;
            } else if (occludedDisplayMode === 'normal') {
              shapeDashed = false;
            }
          }

          ctx.save();
          if (isExcluded) {
            ctx.globalAlpha = overlayOpacity * 0.2;
          } else if (hasSpotlight && !isSelected) {
            // Phase 3 Spotlight: dim all non-selected segmentation shapes so clicked object stands out immediately
            ctx.globalAlpha = overlayOpacity * 0.22;
          } else if (hasFiberHighlight && !isSelected) {
            ctx.globalAlpha = overlayOpacity * 0.34;
          } else if (isSelected) {
            ctx.globalAlpha = 1;
          }
          const primaryStroke = isSelected
            ? s.id.startsWith('fib_perp_')
              ? '#22D3EE'
              : '#FFFFFF'
            : shapeColor;
          ctx.strokeStyle = primaryStroke;
          ctx.fillStyle = showOverlayFill
            ? shapeFill ?? 'transparent'
            : isSelected
            ? 'rgba(56, 189, 248, 0.32)'
            : 'transparent';
          const primaryLineWidth = (isSelected ? 2.8 : 1.8) / zoom;
          ctx.lineWidth = primaryLineWidth;
          if (shapeDashed && !isSelected) ctx.setLineDash([5 / zoom, 3 / zoom]);

          if (s.kind === 'circle' && s.points.length >= 2) {
            const [cx, cy] = s.points[0];
            const [rx] = s.points[1];
            ctx.beginPath();
            ctx.arc(cx, cy, Math.max(1.5, rx), 0, Math.PI * 2);
            if ((showOverlayFill && shapeFill) || isSelected) ctx.fill();
            if (isInstanceShape) {
              ctx.save();
              ctx.setLineDash([]);
              ctx.strokeStyle = 'rgba(2, 6, 23, 0.72)';
              ctx.lineWidth = (isSelected ? 4.4 : 3.0) / zoom;
              ctx.stroke();
              ctx.restore();
            }
            ctx.stroke();
          } else if (s.kind === 'polygon' && s.points.length >= 3) {
            const smoothed = smoothedShapeContours?.get(s.id);
            const outerPts = smoothed ? smoothed.points : s.points;
            const holeLoops = smoothed ? smoothed.holes : s.holes;
            ctx.lineJoin = contourStyle === 'exact' ? 'miter' : 'round';
            ctx.miterLimit = 2;
            ctx.beginPath();
            ctx.moveTo(outerPts[0][0], outerPts[0][1]);
            for (let i = 1; i < outerPts.length; i++) ctx.lineTo(outerPts[i][0], outerPts[i][1]);
            ctx.closePath();
            if (holeLoops && holeLoops.length > 0) {
              for (const hole of holeLoops) {
                if (hole.length < 3) continue;
                ctx.moveTo(hole[0][0], hole[0][1]);
                for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
                ctx.closePath();
              }
            }
            if ((showOverlayFill && shapeFill) || isSelected) ctx.fill('evenodd');
            if (isInstanceShape) {
              ctx.save();
              ctx.setLineDash([]);
              ctx.strokeStyle = 'rgba(2, 6, 23, 0.72)';
              ctx.lineWidth = (isSelected ? 4.4 : 3.0) / zoom;
              ctx.stroke();
              ctx.restore();
            }
            ctx.stroke();
          } else if (s.kind === 'polyline' && s.points.length >= 2) {
            ctx.beginPath();
            ctx.moveTo(s.points[0][0], s.points[0][1]);
            for (let i = 1; i < s.points.length; i++) ctx.lineTo(s.points[i][0], s.points[i][1]);
            ctx.stroke();
          } else if (s.kind === 'point' && s.points.length >= 1) {
            const [px, py] = s.points[0];
            ctx.fillStyle = isSelected ? '#FFFFFF' : shapeColor;
            ctx.beginPath();
            ctx.arc(px, py, (isSelected ? 3.3 : 2.8) / zoom, 0, Math.PI * 2);
            ctx.fill();
          } else if (s.kind === 'box' && s.points.length >= 2) {
            const [x0, y0] = s.points[0];
            const [x1, y1] = s.points[1];
            ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
          }

          // Always render a high-contrast measurement badge for spotlighted object(s)
          if (isSelected && s.objectId !== undefined && s.points.length > 0) {
            const target = result.objects.find((o) => o.id === s.objectId);
            const [lx, ly] = s.points[0];
            const badgeText = target?.diameter
              ? `#${s.objectId} · ${target.diameter.toFixed(1)} ${specimen.calibration.spaceUnit}`
              : target?.area
              ? `#${s.objectId} · ${target.area.toFixed(1)} ${specimen.calibration.spaceUnit}²`
              : `#${s.objectId}`;
            ctx.font = `600 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
            const tw = ctx.measureText(badgeText).width;
            const pad = 4 / zoom;
            const bh = 15 / zoom;
            ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
            ctx.fillRect(lx + 4 / zoom, ly - bh - 4 / zoom, tw + pad * 2, bh);
            ctx.strokeStyle = '#38BDF8';
            ctx.lineWidth = 1 / zoom;
            ctx.strokeRect(lx + 4 / zoom, ly - bh - 4 / zoom, tw + pad * 2, bh);
            ctx.fillStyle = '#F8FAFC';
            ctx.fillText(badgeText, lx + 4 / zoom + pad, ly - 7 / zoom);
          } else if (showOverlayLabels && s.label && zoom >= 0.45) {
            const [lx, ly] = s.points[0];
            const cleanLabel =
              !classificationEnabled && s.objectId !== undefined ? `#${s.objectId}` : s.label;
            ctx.font = `600 ${Math.max(9, 10.5 / zoom)}px "JetBrains Mono", monospace`;
            ctx.fillStyle = shapeColor;
            ctx.fillText(cleanLabel, lx + 4 / zoom, ly - 4 / zoom);
          }
          ctx.restore();
        }
        ctx.restore();

        // Phase 3 Before/After draggable split curtain (left = raw original, right = processed + overlays)
        if (splitCompareOn && !peekOriginal) {
          const splitX = viewWidth * splitRatio;
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, splitX, viewHeight);
          ctx.clip();
          ctx.drawImage(rawCompareCanvas, 0, 0, viewWidth, viewHeight);
          ctx.restore();

          ctx.save();
          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 2 / zoom;
          ctx.beginPath();
          ctx.moveTo(splitX, 0);
          ctx.lineTo(splitX, viewHeight);
          ctx.stroke();

          // Draggable midpoint pill handle
          const midY = viewHeight * 0.5;
          ctx.fillStyle = '#0F172A';
          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 1.6 / zoom;
          ctx.beginPath();
          ctx.arc(splitX, midY, 11 / zoom, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = '#FDE68A';
          ctx.font = `700 ${Math.max(9, 10 / zoom)}px "JetBrains Mono", monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('↔', splitX, midY);
          ctx.restore();
        }

        // 1b. Animated centerline trace highlight when a specific fiber is selected
        if (selectedFiberAxis) {
          const { obj, start, end } = selectedFiberAxis;
          const elapsed = Math.max(0, now - fiberAnimStartRef.current);
          const drawDuration = 680;
          const rawT = Math.min(1, elapsed / drawDuration);
          // Smooth cubic ease-out path drawing along fiber centerline
          const progress = 1 - Math.pow(1 - rawT, 3);
          const curX = start[0] + (end[0] - start[0]) * progress;
          const curY = start[1] + (end[1] - start[1]) * progress;
          const pulse = 0.5 + 0.5 * Math.sin(elapsed * 0.0055);

          ctx.save();
          ctx.globalAlpha = 1;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';

          // Soft ambient outer halo along traced centerline
          ctx.strokeStyle = `rgba(34, 211, 238, ${(0.24 + 0.14 * pulse).toFixed(3)})`;
          ctx.lineWidth = (10 + 2 * pulse) / zoom;
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(curX, curY);
          ctx.stroke();

          // Warm golden-amber inner glow
          ctx.strokeStyle = 'rgba(250, 204, 21, 0.88)';
          ctx.lineWidth = 4.2 / zoom;
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(curX, curY);
          ctx.stroke();

          // Crisp luminous white centerline core
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 1.9 / zoom;
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(curX, curY);
          ctx.stroke();

          // Animated marching energy flow dashes along centerline direction
          ctx.save();
          ctx.strokeStyle = '#22D3EE';
          ctx.lineWidth = 2.0 / zoom;
          ctx.setLineDash([8 / zoom, 10 / zoom]);
          ctx.lineDashOffset = -(elapsed * 0.04) / zoom;
          ctx.beginPath();
          ctx.moveTo(start[0], start[1]);
          ctx.lineTo(curX, curY);
          ctx.stroke();
          ctx.restore();

          // Pulsing start endpoint beacon
          ctx.strokeStyle = `rgba(34, 211, 238, ${(0.45 + 0.45 * (1 - pulse)).toFixed(3)})`;
          ctx.lineWidth = 1.6 / zoom;
          ctx.beginPath();
          ctx.arc(start[0], start[1], (4.5 + 4.5 * pulse) / zoom, 0, Math.PI * 2);
          ctx.stroke();
          ctx.fillStyle = '#FDE047';
          ctx.beginPath();
          ctx.arc(start[0], start[1], 3.2 / zoom, 0, Math.PI * 2);
          ctx.fill();

          // End endpoint beacon (appears once draw-in reaches the end)
          if (rawT >= 0.98) {
            ctx.strokeStyle = `rgba(34, 211, 238, ${(0.45 + 0.45 * (1 - pulse)).toFixed(3)})`;
            ctx.lineWidth = 1.6 / zoom;
            ctx.beginPath();
            ctx.arc(end[0], end[1], (4.5 + 4.5 * pulse) / zoom, 0, Math.PI * 2);
            ctx.stroke();
            ctx.fillStyle = '#FDE047';
            ctx.beginPath();
            ctx.arc(end[0], end[1], 3.2 / zoom, 0, Math.PI * 2);
            ctx.fill();
          }

          // Traveling luminous scan bead gliding along centerline (leading comet during draw-in, then smooth scan)
          const beadT =
            rawT < 1
              ? progress
              : 0.5 - 0.5 * Math.cos(((elapsed - drawDuration) / 2200) * Math.PI * 2);
          const bx = start[0] + (end[0] - start[0]) * beadT;
          const by = start[1] + (end[1] - start[1]) * beadT;
          ctx.fillStyle = 'rgba(34, 211, 238, 0.36)';
          ctx.beginPath();
          ctx.arc(bx, by, 7.5 / zoom, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#FFFFFF';
          ctx.beginPath();
          ctx.arc(bx, by, 3.0 / zoom, 0, Math.PI * 2);
          ctx.fill();

          // High-contrast floating centerline telemetry badge at fiber midpoint
          const midX = (start[0] + end[0]) * 0.5;
          const midY = (start[1] + end[1]) * 0.5;
          const badgeText = `F#${obj.id} · ${obj.diameter?.toFixed(1) ?? '—'} ${specimen.calibration.spaceUnit} · ${obj.orientationDeg?.toFixed(1) ?? '0'}°`;
          ctx.font = `600 ${11 / zoom}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(badgeText).width;
          const padX = 6 / zoom;
          const boxH = 17 / zoom;
          const boxX = midX - tw / 2 - padX;
          const boxY = midY - boxH - 10 / zoom;
          ctx.fillStyle = 'rgba(7, 10, 18, 0.9)';
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.85)';
          ctx.lineWidth = 1.2 / zoom;
          ctx.fillRect(boxX, boxY, tw + padX * 2, boxH);
          ctx.strokeRect(boxX, boxY, tw + padX * 2, boxH);
          ctx.fillStyle = '#FDE047';
          ctx.fillText(badgeText, boxX + padX, boxY + 12.2 / zoom);

          ctx.restore();
        }

        // 1c. Automatic subtle red highlight boxes for low-contrast / low-confidence segments
        if (showLowConfHighlight && visibleLowConfSegments.length > 0) {
          for (const seg of visibleLowConfSegments) {
            const { x, y, width: bw, height: bh } = seg.bbox;
            const isHovered = hoveredLowConfId === seg.id;
            const isActive = activeCorrectionSegId === seg.id;

            ctx.save();
            // Subtle translucent rose tint
            ctx.fillStyle = isActive
              ? 'rgba(244, 63, 94, 0.18)'
              : isHovered
              ? 'rgba(244, 63, 94, 0.14)'
              : 'rgba(244, 63, 94, 0.075)';
            ctx.fillRect(x, y, bw, bh);

            // Subtle dashed rose border (solid & slightly brighter when hovered or active)
            ctx.strokeStyle = isActive
              ? 'rgba(251, 113, 133, 0.95)'
              : isHovered
              ? 'rgba(251, 113, 133, 0.85)'
              : 'rgba(244, 63, 94, 0.58)';
            ctx.lineWidth = (isActive ? 2.0 : isHovered ? 1.7 : 1.25) / zoom;
            if (!isActive) ctx.setLineDash([4.5 / zoom, 3 / zoom]);
            ctx.strokeRect(x, y, bw, bh);
            ctx.setLineDash([]);

            // Subtle corner brackets
            const tk = Math.min(8 / zoom, bw * 0.25, bh * 0.25);
            ctx.strokeStyle = isActive || isHovered ? 'rgba(253, 164, 175, 0.95)' : 'rgba(244, 63, 94, 0.78)';
            ctx.lineWidth = (isActive ? 2.0 : 1.5) / zoom;
            ctx.beginPath();
            ctx.moveTo(x, y + tk); ctx.lineTo(x, y); ctx.lineTo(x + tk, y);
            ctx.moveTo(x + bw - tk, y); ctx.lineTo(x + bw, y); ctx.lineTo(x + bw, y + tk);
            ctx.moveTo(x, y + bh - tk); ctx.lineTo(x, y + bh); ctx.lineTo(x + tk, y + bh);
            ctx.moveTo(x + bw - tk, y + bh); ctx.lineTo(x + bw, y + bh); ctx.lineTo(x + bw, y + bh - tk);
            ctx.stroke();

            // Clean hover-only label without percentage confidence clutter
            if (isHovered || isActive) {
              const tag = `${lang === 'zh' ? seg.labelZh : seg.labelEn} (${lang === 'zh' ? '点击纠偏' : 'Click to fix'})`;
              ctx.font = `600 ${Math.max(8.5, 9.5 / zoom)}px "JetBrains Mono", monospace`;
              const tw = ctx.measureText(tag).width;
              const padX = 4 / zoom;
              const tagH = 13 / zoom;
              const tagY = y > tagH + 2 / zoom ? y - tagH - 1.5 / zoom : y + 1.5 / zoom;
              ctx.fillStyle = isActive ? 'rgba(136, 19, 55, 0.92)' : 'rgba(15, 10, 16, 0.78)';
              ctx.fillRect(x, tagY, tw + padX * 2, tagH);
              ctx.fillStyle = '#FECDD3';
              ctx.fillText(tag, x + padX, tagY + 9.8 / zoom);
            }
            ctx.restore();
          }
        }
      }

      // 2. SAM-style prompt contours & points
      for (const poly of displayedPromptContours) {
        ctx.save();
        ctx.lineJoin = contourStyle === 'exact' ? 'miter' : 'round';
        ctx.miterLimit = 2;
        ctx.beginPath();
        ctx.moveTo(poly.points[0][0], poly.points[0][1]);
        for (let i = 1; i < poly.points.length; i++) ctx.lineTo(poly.points[i][0], poly.points[i][1]);
        ctx.closePath();
        for (const hole of poly.holes) {
          if (hole.length < 3) continue;
          ctx.moveTo(hole[0][0], hole[0][1]);
          for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
          ctx.closePath();
        }
        ctx.fillStyle = 'rgba(16, 185, 129, 0.22)';
        ctx.fill('evenodd');
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 1.8 / zoom;
        ctx.stroke();
        const areaPhys = poly.areaPx * specimen.calibration.pixelSize * specimen.calibration.pixelSize;
        ctx.font = `600 ${10 / zoom}px "JetBrains Mono", monospace`;
        ctx.fillStyle = '#6EE7B7';
        ctx.fillText(
          `SAM ${areaPhys.toFixed(1)} ${specimen.calibration.spaceUnit}²`,
          poly.cx + 5 / zoom,
          poly.cy - 4 / zoom
        );
        ctx.restore();
      }
      for (const pt of prompts) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 4.5 / zoom, 0, Math.PI * 2);
        ctx.fillStyle = pt.positive ? '#10B981' : '#F43F5E';
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.2 / zoom;
        ctx.stroke();
        ctx.restore();
      }

      // 3. Active Learning GT annotations (SAM-click, closed-loop brush fills, imported seg contours, freehand brush)
      const allStrokes = liveStroke ? [...strokes, liveStroke] : strokes;
      for (const st of allStrokes) {
        const isEraseHover = toolMode === 'erase_stroke' && hoveredEraseStrokeId === st.id;
        const meta = BRUSH_CLASS_COLORS[st.classId] ?? BRUSH_CLASS_COLORS[1];
        const drawColor = isEraseHover ? '#F43F5E' : meta.color;
        if (st.polygon && st.polygon.length >= 3) {
          ctx.save();
          ctx.lineJoin = contourStyle === 'exact' ? 'miter' : 'round';
          ctx.miterLimit = 2;
          ctx.beginPath();
          ctx.moveTo(st.polygon[0][0], st.polygon[0][1]);
          for (let i = 1; i < st.polygon.length; i++) ctx.lineTo(st.polygon[i][0], st.polygon[i][1]);
          ctx.closePath();
          if (st.holes) {
            for (const hole of st.holes) {
              if (hole.length < 3) continue;
              ctx.moveTo(hole[0][0], hole[0][1]);
              for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
              ctx.closePath();
            }
          }
          ctx.fillStyle = drawColor;
          ctx.globalAlpha = isEraseHover ? 0.45 : st.source === 'imported_seg' ? 0.22 : 0.3;
          ctx.fill('evenodd');
          ctx.globalAlpha = 0.95;
          ctx.strokeStyle = drawColor;
          ctx.lineWidth = (isEraseHover ? 2.4 : 1.6) / zoom;
          if (isEraseHover) ctx.setLineDash([4 / zoom, 3 / zoom]);
          ctx.stroke();
          ctx.restore();
          continue;
        }
        if (st.points.length === 0) continue;
        ctx.save();
        ctx.strokeStyle = drawColor;
        ctx.fillStyle = drawColor;
        ctx.globalAlpha = isEraseHover ? 0.8 : 0.55;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.lineWidth = st.radius * 2;
        if (st.points.length === 1) {
          ctx.beginPath();
          ctx.arc(st.points[0][0], st.points[0][1], st.radius, 0, Math.PI * 2);
          ctx.fill();
        } else {
          ctx.beginPath();
          ctx.moveTo(st.points[0][0], st.points[0][1]);
          for (let i = 1; i < st.points.length; i++) ctx.lineTo(st.points[i][0], st.points[i][1]);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3b. Live SAM Hover Preview (for Smart Click GT & Smart Click Measure)
      if (hoverSegPreview && (toolMode === 'smart_gt' || toolMode === 'measure_object')) {
        const previewPts =
          contourStyle === 'smooth' ? smoothPixelContour(hoverSegPreview.points) : hoverSegPreview.points;
        const previewColor =
          toolMode === 'smart_gt'
            ? (BRUSH_CLASS_COLORS[brushClassId] ?? BRUSH_CLASS_COLORS[1]).color
            : '#22D3EE';
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(previewPts[0][0], previewPts[0][1]);
        for (let i = 1; i < previewPts.length; i++) ctx.lineTo(previewPts[i][0], previewPts[i][1]);
        ctx.closePath();
        for (const hole of hoverSegPreview.holes) {
          if (hole.length < 3) continue;
          ctx.moveTo(hole[0][0], hole[0][1]);
          for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
          ctx.closePath();
        }
        ctx.fillStyle = previewColor;
        ctx.globalAlpha = 0.2;
        ctx.fill('evenodd');
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = previewColor;
        ctx.lineWidth = 1.8 / zoom;
        ctx.setLineDash([5 / zoom, 3 / zoom]);
        ctx.stroke();
        ctx.setLineDash([]);

        if (toolMode === 'measure_object') {
          const { majorAxis, minorAxis, lengthPhys, widthPhys, areaPhys, areaUnit } =
            hoverSegPreview.metrics;
          // Preview principal Length & Width axes
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.92)';
          ctx.lineWidth = 1.4 / zoom;
          ctx.beginPath();
          ctx.moveTo(majorAxis[0][0], majorAxis[0][1]);
          ctx.lineTo(majorAxis[1][0], majorAxis[1][1]);
          ctx.stroke();
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.92)';
          ctx.setLineDash([3 / zoom, 2.5 / zoom]);
          ctx.beginPath();
          ctx.moveTo(minorAxis[0][0], minorAxis[0][1]);
          ctx.lineTo(minorAxis[1][0], minorAxis[1][1]);
          ctx.stroke();
          ctx.setLineDash([]);

          const u = specimen.calibration.spaceUnit;
          const sensSuffix =
            sensWheelFlash || Math.abs(samSensitivity - 1.0) > 0.01
              ? ` · ${lang === 'zh' ? '阈值' : 'T'} ${samSensitivity.toFixed(2)}`
              : '';
          const tag = `${lengthPhys.toFixed(1)}×${widthPhys.toFixed(1)} ${u} · ${areaPhys.toFixed(1)} ${areaUnit}${sensSuffix}`;
          ctx.font = `600 ${Math.max(9.5, 10.5 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(tag).width;
          const lx = Math.max(4 / zoom, Math.min(viewWidth - tw - 12 / zoom, hoverSegPreview.cx - tw * 0.5));
          const ly = Math.max(18 / zoom, hoverSegPreview.metrics.bbox.y - 6 / zoom);
          ctx.fillStyle = 'rgba(7, 10, 18, 0.9)';
          ctx.fillRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
          ctx.strokeStyle = sensWheelFlash ? 'rgba(251, 191, 36, 0.95)' : 'rgba(34, 211, 238, 0.7)';
          ctx.lineWidth = (sensWheelFlash ? 1.4 : 1) / zoom;
          ctx.strokeRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
          ctx.fillStyle = sensWheelFlash ? '#FEF3C7' : '#E0F2FE';
          ctx.fillText(tag, lx, ly - 1.5 / zoom);
        } else {
          const { areaPhys, areaUnit } = hoverSegPreview.metrics;
          const meta = BRUSH_CLASS_COLORS[brushClassId] ?? BRUSH_CLASS_COLORS[1];
          const sensSuffix =
            sensWheelFlash || Math.abs(samSensitivity - 1.0) > 0.01
              ? ` · ${lang === 'zh' ? '阈值' : 'T'} ${samSensitivity.toFixed(2)}`
              : '';
          const tag = `+ ${lang === 'zh' ? meta.zh : meta.en} · ${areaPhys.toFixed(1)} ${areaUnit}${sensSuffix}`;
          ctx.font = `600 ${Math.max(9.5, 10 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(tag).width;
          const lx = Math.max(4 / zoom, Math.min(viewWidth - tw - 12 / zoom, hoverSegPreview.cx - tw * 0.5));
          const ly = Math.max(18 / zoom, hoverSegPreview.metrics.bbox.y - 6 / zoom);
          ctx.fillStyle = 'rgba(7, 10, 18, 0.9)';
          ctx.fillRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
          ctx.strokeStyle = sensWheelFlash ? '#F59E0B' : previewColor;
          ctx.lineWidth = (sensWheelFlash ? 1.4 : 1) / zoom;
          ctx.strokeRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
          ctx.fillStyle = sensWheelFlash ? '#FEF3C7' : '#F8FAFC';
          ctx.fillText(tag, lx, ly - 1.5 / zoom);
        }
        ctx.restore();
      }

      // 3c. SAM Boundary Refine Preview (Original coarse boundary vs SAM-refined boundary)
      if (
        toolMode === 'boundary_refine' &&
        activeRefineProposal &&
        !isRawSource &&
        !isCropPreview
      ) {
        const prop = activeRefineProposal;
        const isLocked = Boolean(lockedRefineProposal);
        const origPts = prop.originalPoints;
        const refinedPts =
          contourStyle === 'smooth'
            ? smoothPixelContour(prop.refinedPoints)
            : prop.refinedPoints;

        ctx.save();
        // Original coarse contour in dashed amber for clear before/after diff
        if (origPts.length >= 3) {
          ctx.beginPath();
          ctx.moveTo(origPts[0][0], origPts[0][1]);
          for (let i = 1; i < origPts.length; i++) ctx.lineTo(origPts[i][0], origPts[i][1]);
          ctx.closePath();
          ctx.strokeStyle = 'rgba(251, 146, 60, 0.9)';
          ctx.lineWidth = 1.5 / zoom;
          ctx.setLineDash([4.5 / zoom, 3 / zoom]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // SAM-refined contour in luminous emerald with subtle translucent fill
        if (refinedPts.length >= 3) {
          ctx.lineJoin = contourStyle === 'exact' ? 'miter' : 'round';
          ctx.miterLimit = 2;
          ctx.beginPath();
          ctx.moveTo(refinedPts[0][0], refinedPts[0][1]);
          for (let i = 1; i < refinedPts.length; i++) {
            ctx.lineTo(refinedPts[i][0], refinedPts[i][1]);
          }
          ctx.closePath();
          for (const hole of prop.refinedHoles) {
            if (hole.length < 3) continue;
            ctx.moveTo(hole[0][0], hole[0][1]);
            for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
            ctx.closePath();
          }
          ctx.fillStyle = isLocked ? 'rgba(16, 185, 129, 0.26)' : 'rgba(16, 185, 129, 0.19)';
          ctx.fill('evenodd');

          if (isLocked) {
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.45)';
            ctx.lineWidth = 5.2 / zoom;
            ctx.stroke();
          }
          ctx.strokeStyle = '#10B981';
          ctx.lineWidth = (isLocked ? 2.3 : 1.9) / zoom;
          ctx.stroke();
        }

        // Compact floating diff badge above refined segment bbox
        const areaSign = prop.areaDeltaPct >= 0 ? '+' : '';
        const edgeSign = prop.edgeGainPct >= 0 ? '+' : '';
        const hint = isLocked
          ? lang === 'zh'
            ? 'Enter/双击确认'
            : 'Enter/DblClick Apply'
          : lang === 'zh'
          ? '单击锁定'
          : 'Click Lock';
        const tag = `#${prop.objectId} · ΔA ${areaSign}${prop.areaDeltaPct.toFixed(1)}% · Edge ${edgeSign}${prop.edgeGainPct.toFixed(0)}% · ${hint}`;
        ctx.font = `600 ${Math.max(9.5, 10 / zoom)}px "JetBrains Mono", monospace`;
        const tw = ctx.measureText(tag).width;
        const lx = Math.max(
          4 / zoom,
          Math.min(viewWidth - tw - 12 / zoom, prop.metrics.cx - tw * 0.5)
        );
        const ly = Math.max(18 / zoom, prop.metrics.bbox.y - 6 / zoom);
        ctx.fillStyle = isLocked ? 'rgba(6, 28, 22, 0.94)' : 'rgba(7, 10, 18, 0.9)';
        ctx.fillRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
        ctx.strokeStyle = isLocked ? '#34D399' : 'rgba(16, 185, 129, 0.8)';
        ctx.lineWidth = 1.1 / zoom;
        ctx.strokeRect(lx - 4 / zoom, ly - 12 / zoom, tw + 8 / zoom, 15 / zoom);
        ctx.fillStyle = '#A7F3D0';
        ctx.fillText(tag, lx, ly - 1.5 / zoom);
        ctx.restore();
      }

      // 4. Manual ruler / profile lines / smart click-measured objects
      const drawLineOverlay = (
        p1: [number, number],
        p2: [number, number],
        label: string,
        color: string
      ) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.8 / zoom;
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.stroke();
        for (const [px, py] of [p1, p2]) {
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(px, py, 3 / zoom, 0, Math.PI * 2);
          ctx.fill();
        }
        const mx = (p1[0] + p2[0]) * 0.5;
        const my = (p1[1] + p2[1]) * 0.5;
        ctx.font = `600 ${11 / zoom}px "JetBrains Mono", monospace`;
        ctx.fillStyle = '#FFFFFF';
        ctx.fillText(label, mx + 6 / zoom, my - 6 / zoom);
        ctx.restore();
      };

      measurements.forEach((m, mIdx) => {
        if (m.kind === 'object' && m.objectMetrics) {
          const om = m.objectMetrics;
          const pts = contourStyle === 'smooth' ? smoothPixelContour(om.polygon) : om.polygon;
          if (pts.length < 3) return;
          ctx.save();
          ctx.lineJoin = contourStyle === 'exact' ? 'miter' : 'round';
          ctx.miterLimit = 2;
          ctx.beginPath();
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
          ctx.closePath();
          if (om.holes) {
            for (const hole of om.holes) {
              if (hole.length < 3) continue;
              ctx.moveTo(hole[0][0], hole[0][1]);
              for (let i = 1; i < hole.length; i++) ctx.lineTo(hole[i][0], hole[i][1]);
              ctx.closePath();
            }
          }
          ctx.fillStyle = 'rgba(16, 185, 129, 0.16)';
          ctx.fill('evenodd');
          ctx.strokeStyle = '#34D399';
          ctx.lineWidth = 1.8 / zoom;
          ctx.stroke();

          // Orthogonal Major (Length, amber solid) & Minor (Width, cyan dashed) axes
          const drawAxisWithCaps = (
            a: [number, number],
            b: [number, number],
            color: string,
            dashed: boolean
          ) => {
            const dx = b[0] - a[0];
            const dy = b[1] - a[1];
            const dLen = Math.hypot(dx, dy) || 1;
            const nx = -dy / dLen;
            const ny = dx / dLen;
            const cap = 4 / zoom;
            ctx.save();
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.4 / zoom;
            if (dashed) ctx.setLineDash([3.5 / zoom, 2.5 / zoom]);
            ctx.beginPath();
            ctx.moveTo(a[0], a[1]);
            ctx.lineTo(b[0], b[1]);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(a[0] - nx * cap, a[1] - ny * cap);
            ctx.lineTo(a[0] + nx * cap, a[1] + ny * cap);
            ctx.moveTo(b[0] - nx * cap, b[1] - ny * cap);
            ctx.lineTo(b[0] + nx * cap, b[1] + ny * cap);
            ctx.stroke();
            ctx.restore();
          };

          drawAxisWithCaps(om.majorAxis[0], om.majorAxis[1], '#FBBF24', false);
          drawAxisWithCaps(om.minorAxis[0], om.minorAxis[1], '#22D3EE', true);

          // Compact measurement readout plate above object bbox
          const tag = `#${mIdx + 1} ${om.lengthPhys.toFixed(1)}×${om.widthPhys.toFixed(1)} ${m.unit} · ${om.areaPhys.toFixed(1)} ${om.areaUnit}`;
          ctx.font = `600 ${Math.max(9.5, 10 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(tag).width;
          const tx = Math.max(4 / zoom, Math.min(viewWidth - tw - 10 / zoom, om.cx - tw * 0.5));
          const ty = Math.max(16 / zoom, om.bbox.y - 5 / zoom);
          ctx.fillStyle = 'rgba(7, 10, 18, 0.88)';
          ctx.fillRect(tx - 4 / zoom, ty - 11.5 / zoom, tw + 8 / zoom, 14.5 / zoom);
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.75)';
          ctx.lineWidth = 1 / zoom;
          ctx.strokeRect(tx - 4 / zoom, ty - 11.5 / zoom, tw + 8 / zoom, 14.5 / zoom);
          ctx.fillStyle = '#A7F3D0';
          ctx.fillText(tag, tx, ty - 1.5 / zoom);
          ctx.restore();
          return;
        }

        const layerTag =
          m.kind === 'profile' && m.profile?.layerCount && m.profile.layerCount > 0
            ? lang === 'zh'
              ? ` · ${m.profile.layerCount}层 (均值 ${m.profile.meanLayerThickness?.toFixed(1) ?? '—'} ${m.unit})`
              : ` · ${m.profile.layerCount}L (avg ${m.profile.meanLayerThickness?.toFixed(1) ?? '—'} ${m.unit})`
            : '';
        drawLineOverlay(
          m.p1,
          m.p2,
          `${m.kind === 'profile' ? 'Profile ' : ''}${m.lengthPhys.toFixed(1)} ${m.unit}${layerTag}`,
          m.kind === 'profile' ? '#A78BFA' : '#FBBF24'
        );

        // Draw crisp perpendicular interface tick marks along manual profile line
        if (m.kind === 'profile' && m.profile && m.profile.edges.length > 0 && m.lengthPhys > 1e-6) {
          const dx = m.p2[0] - m.p1[0];
          const dy = m.p2[1] - m.p1[1];
          const len = Math.hypot(dx, dy) || 1;
          const perpX = -dy / len;
          const perpY = dx / len;
          const tickHalf = 5 / zoom;
          ctx.save();
          ctx.strokeStyle = '#22D3EE';
          ctx.lineWidth = 1.4 / zoom;
          for (const edgePos of m.profile.edges) {
            const frac = Math.max(0, Math.min(1, edgePos / m.lengthPhys));
            const ex = m.p1[0] + dx * frac;
            const ey = m.p1[1] + dy * frac;
            ctx.beginPath();
            ctx.moveTo(ex - perpX * tickHalf, ey - perpY * tickHalf);
            ctx.lineTo(ex + perpX * tickHalf, ey + perpY * tickHalf);
            ctx.stroke();
          }
          ctx.restore();
        }
      });
      // Live pre-drag hover magnetic lock indicator for scale-bar start endpoint
      if (toolMode === 'calibrate_line' && !activeDragLine && hoverCalSnap) {
        const [hx, hy] = hoverCalSnap.point;
        const r = 4.5 / zoom;
        const arm = 9 / zoom;
        ctx.save();
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 1.6 / zoom;
        ctx.beginPath();
        ctx.moveTo(hx - arm, hy);
        ctx.lineTo(hx + arm, hy);
        ctx.moveTo(hx, hy - arm);
        ctx.lineTo(hx, hy + arm);
        ctx.stroke();
        ctx.fillStyle = 'rgba(16, 185, 129, 0.25)';
        ctx.beginPath();
        ctx.arc(hx, hy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        const tip = lang === 'zh' ? '起点已吸附（按住拖动）' : 'Start snapped (drag)';
        ctx.font = `600 ${Math.max(9.5, 10 / zoom)}px "JetBrains Mono", monospace`;
        const tw = ctx.measureText(tip).width;
        const tx = hx + 8 / zoom;
        const ty = Math.max(4 / zoom, hy - 18 / zoom);
        ctx.fillStyle = 'rgba(6, 20, 16, 0.9)';
        ctx.fillRect(tx - 4 / zoom, ty, tw + 8 / zoom, 14 / zoom);
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 1 / zoom;
        ctx.strokeRect(tx - 4 / zoom, ty, tw + 8 / zoom, 14 / zoom);
        ctx.fillStyle = '#6EE7B7';
        ctx.fillText(tip, tx, ty + 10.5 / zoom);
        ctx.restore();
      }
      if (activeDragLine) {
        const lenPx = Math.hypot(
          activeDragLine.p2[0] - activeDragLine.p1[0],
          activeDragLine.p2[1] - activeDragLine.p1[1]
        );
        if (toolMode === 'calibrate_line') {
          const snapped = liveCalSnap;
          const [x1, y1] = snapped ? snapped.p1 : activeDragLine.p1;
          const [x2, y2] = snapped ? snapped.p2 : activeDragLine.p2;
          const dispLen = snapped ? snapped.lengthPx : lenPx;
          const startLocked = Boolean(snapped ? snapped.startSnapped ?? true : calStartSnappedRef.current);
          const endLocked = Boolean(snapped ? snapped.endSnapped ?? true : false);
          const bothLocked = startLocked && endLocked;
          const dx = x2 - x1;
          const dy = y2 - y1;
          const dLen = Math.hypot(dx, dy) || 1;
          const pxNorm = -dy / dLen;
          const pyNorm = dx / dLen;
          const cap = 7 / zoom;
          ctx.save();
          if (snapped) {
            // Subtle dashed guide showing user's rough hand stroke before magnetic lock
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
            ctx.lineWidth = 1.2 / zoom;
            ctx.setLineDash([4 / zoom, 3 / zoom]);
            ctx.beginPath();
            ctx.moveTo(activeDragLine.p1[0], activeDragLine.p1[1]);
            ctx.lineTo(activeDragLine.p2[0], activeDragLine.p2[1]);
            ctx.stroke();
            ctx.setLineDash([]);
          }
          ctx.strokeStyle = bothLocked ? '#10B981' : '#34D399';
          ctx.lineWidth = (bothLocked ? 2.4 : 2.0) / zoom;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.moveTo(x1 - pxNorm * cap, y1 - pyNorm * cap);
          ctx.lineTo(x1 + pxNorm * cap, y1 + pyNorm * cap);
          ctx.moveTo(x2 - pxNorm * cap, y2 - pyNorm * cap);
          ctx.lineTo(x2 + pxNorm * cap, y2 + pyNorm * cap);
          ctx.stroke();
          // Render independent magnetic lock rings on start (p1) and end (p2) endpoints
          const r = 3.5 / zoom;
          ctx.fillStyle = '#34D399';
          ctx.strokeStyle = '#022C22';
          ctx.lineWidth = 1.2 / zoom;
          if (startLocked) {
            ctx.beginPath();
            ctx.arc(x1, y1, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
          if (endLocked) {
            ctx.beginPath();
            ctx.arc(x2, y2, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
          const label = bothLocked
            ? lang === 'zh'
              ? `双端已吸附: ${dispLen.toFixed(1)} px`
              : `Both Ends Snapped: ${dispLen.toFixed(1)} px`
            : startLocked
            ? lang === 'zh'
              ? `起点已吸附: ${dispLen.toFixed(1)} px`
              : `Start Snapped: ${dispLen.toFixed(1)} px`
            : endLocked
            ? lang === 'zh'
              ? `终点已吸附: ${dispLen.toFixed(1)} px`
              : `End Snapped: ${dispLen.toFixed(1)} px`
            : `Scale Bar: ${dispLen.toFixed(1)} px`;
          ctx.font = `600 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(label).width;
          const mx = (x1 + x2) * 0.5;
          const my = Math.max(4 / zoom, Math.min(y1, y2) - 20 / zoom);
          ctx.fillStyle = 'rgba(6, 20, 16, 0.92)';
          ctx.fillRect(mx - tw * 0.5 - 6 / zoom, my, tw + 12 / zoom, 16 / zoom);
          ctx.strokeStyle = bothLocked ? '#10B981' : '#34D399';
          ctx.lineWidth = 1.1 / zoom;
          ctx.strokeRect(mx - tw * 0.5 - 6 / zoom, my, tw + 12 / zoom, 16 / zoom);
          ctx.fillStyle = '#6EE7B7';
          ctx.fillText(label, mx - tw * 0.5, my + 11.5 / zoom);
          ctx.restore();
        } else {
          drawLineOverlay(
            activeDragLine.p1,
            activeDragLine.p2,
            `${(lenPx * specimen.calibration.pixelSize).toFixed(1)} ${specimen.calibration.spaceUnit}`,
            toolMode === 'measure_profile' ? '#A78BFA' : '#FBBF24'
          );
        }
      }

      // 4a. Persisted Manual Scale-Bar Calibration Line (while calibrating before info-bar crop)
      if (manualCalLine && !activeDragLine) {
        const [x1, y1] = manualCalLine.p1;
        const [x2, y2] = manualCalLine.p2;
        const dx = x2 - x1;
        const dy = y2 - y1;
        const dLen = Math.hypot(dx, dy) || 1;
        const pxNorm = -dy / dLen;
        const pyNorm = dx / dLen;
        const cap = 7 / zoom;
        ctx.save();
        ctx.strokeStyle = '#10B981';
        ctx.lineWidth = 2.1 / zoom;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.moveTo(x1 - pxNorm * cap, y1 - pyNorm * cap);
        ctx.lineTo(x1 + pxNorm * cap, y1 + pyNorm * cap);
        ctx.moveTo(x2 - pxNorm * cap, y2 - pyNorm * cap);
        ctx.lineTo(x2 + pxNorm * cap, y2 + pyNorm * cap);
        ctx.stroke();
        if (manualCalLine.snapped) {
          const r = 3.2 / zoom;
          ctx.fillStyle = '#34D399';
          ctx.strokeStyle = '#022C22';
          ctx.lineWidth = 1.1 / zoom;
          for (const [ex, ey] of [[x1, y1], [x2, y2]]) {
            ctx.beginPath();
            ctx.arc(ex, ey, r, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }
        }
        const label = manualCalLine.snapped
          ? lang === 'zh'
            ? `已吸附标尺 ${manualCalLine.lengthPx.toFixed(1)} px`
            : `Snapped Bar ${manualCalLine.lengthPx.toFixed(1)} px`
          : lang === 'zh'
          ? `标定线段 ${manualCalLine.lengthPx.toFixed(1)} px`
          : `Cal Bar ${manualCalLine.lengthPx.toFixed(1)} px`;
        ctx.font = `600 ${Math.max(10, 10.5 / zoom)}px "JetBrains Mono", monospace`;
        const tw = ctx.measureText(label).width;
        const mx = (x1 + x2) * 0.5;
        const my = Math.max(4 / zoom, Math.min(y1, y2) - 18 / zoom);
        ctx.fillStyle = 'rgba(6, 20, 16, 0.9)';
        ctx.fillRect(mx - tw * 0.5 - 5 / zoom, my, tw + 10 / zoom, 15 / zoom);
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.85)';
        ctx.lineWidth = 1 / zoom;
        ctx.strokeRect(mx - tw * 0.5 - 5 / zoom, my, tw + 10 / zoom, 15 / zoom);
        ctx.fillStyle = '#6EE7B7';
        ctx.fillText(label, mx - tw * 0.5, my + 11 / zoom);
        ctx.restore();
      }

      // 4b. Manual ROI overlay (dim excluded region outside ROI + crisp cyan dashed frame)
      const displayRoi: RoiRect | null = activeDragRoi
        ? {
            x: Math.round(Math.min(activeDragRoi.p1[0], activeDragRoi.p2[0])),
            y: Math.round(Math.min(activeDragRoi.p1[1], activeDragRoi.p2[1])),
            width: Math.round(Math.abs(activeDragRoi.p2[0] - activeDragRoi.p1[0])),
            height: Math.round(Math.abs(activeDragRoi.p2[1] - activeDragRoi.p1[1])),
          }
        : roi;

      if (displayRoi && displayRoi.width >= 2 && displayRoi.height >= 2 && !isRawSource) {
        const rx = Math.max(0, Math.min(viewWidth - 1, displayRoi.x));
        const ry = Math.max(0, Math.min(viewHeight - 1, displayRoi.y));
        const rw = Math.min(viewWidth - rx, displayRoi.width);
        const rh = Math.min(viewHeight - ry, displayRoi.height);
        if (rw >= 2 && rh >= 2) {
          ctx.save();
          // Dim regions outside ROI using evenodd cutout path
          ctx.fillStyle = activeDragRoi ? 'rgba(4, 7, 15, 0.44)' : 'rgba(4, 7, 15, 0.56)';
          ctx.beginPath();
          ctx.rect(0, 0, viewWidth, viewHeight);
          ctx.rect(rx, ry, rw, rh);
          ctx.fill('evenodd');

          // High-contrast dark outer halo so ROI boundary is unmistakable on bright or dark micrographs
          ctx.strokeStyle = 'rgba(2, 6, 23, 0.94)';
          ctx.lineWidth = 5.6 / zoom;
          ctx.setLineDash([]);
          ctx.strokeRect(rx, ry, rw, rh);

          // Vivid thick cyan dashed primary border
          ctx.strokeStyle = activeDragRoi ? '#38BDF8' : '#22D3EE';
          ctx.lineWidth = 3.0 / zoom;
          ctx.setLineDash([10 / zoom, 5 / zoom]);
          ctx.strokeRect(rx, ry, rw, rh);
          ctx.setLineDash([]);

          // Crisp bright inner accent hairline
          if (rw > 6 / zoom && rh > 6 / zoom) {
            const inset = 2.0 / zoom;
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
            ctx.lineWidth = 1.0 / zoom;
            ctx.strokeRect(rx + inset, ry + inset, rw - inset * 2, rh - inset * 2);
          }

          // Bold corner registration L-brackets with dark backing
          const tick = Math.min(18 / zoom, rw * 0.28, rh * 0.28);
          const drawRoiCorners = () => {
            ctx.beginPath();
            ctx.moveTo(rx, ry + tick); ctx.lineTo(rx, ry); ctx.lineTo(rx + tick, ry);
            ctx.moveTo(rx + rw - tick, ry); ctx.lineTo(rx + rw, ry); ctx.lineTo(rx + rw, ry + tick);
            ctx.moveTo(rx, ry + rh - tick); ctx.lineTo(rx, ry + rh); ctx.lineTo(rx + tick, ry + rh);
            ctx.moveTo(rx + rw - tick, ry + rh); ctx.lineTo(rx + rw, ry + rh); ctx.lineTo(rx + rw, ry + rh - tick);
            ctx.stroke();
          };
          ctx.strokeStyle = 'rgba(2, 6, 23, 0.94)';
          ctx.lineWidth = 6.2 / zoom;
          drawRoiCorners();
          ctx.strokeStyle = '#67E8F9';
          ctx.lineWidth = 3.2 / zoom;
          drawRoiCorners();

          // Solid high-contrast corner handle squares
          const hs = 6.6 / zoom;
          const corners: [number, number][] = [
            [rx, ry],
            [rx + rw, ry],
            [rx, ry + rh],
            [rx + rw, ry + rh],
          ];
          ctx.fillStyle = '#ECFEFF';
          ctx.strokeStyle = '#0891B2';
          ctx.lineWidth = 1.6 / zoom;
          for (const [cx, cy] of corners) {
            ctx.fillRect(cx - hs * 0.5, cy - hs * 0.5, hs, hs);
            ctx.strokeRect(cx - hs * 0.5, cy - hs * 0.5, hs, hs);
          }

          // High-contrast ROI header plate at top-left of box
          const roiTag =
            lang === 'zh'
              ? `ROI ${rw}×${rh} px · 分析区域`
              : `ROI ${rw}×${rh} px · Active`;
          ctx.font = `700 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(roiTag).width;
          const padX = 7 / zoom;
          const accentW = 3.5 / zoom;
          const tagH = 18 / zoom;
          const tagY = ry > tagH + 5 / zoom ? ry - tagH - 4 / zoom : ry + 4 / zoom;
          ctx.fillStyle = 'rgba(2, 6, 23, 0.94)';
          ctx.fillRect(rx, tagY, tw + padX * 2 + accentW, tagH);
          ctx.fillStyle = '#22D3EE';
          ctx.fillRect(rx, tagY, accentW, tagH);
          ctx.strokeStyle = '#22D3EE';
          ctx.lineWidth = 1.4 / zoom;
          ctx.strokeRect(rx, tagY, tw + padX * 2 + accentW, tagH);
          ctx.fillStyle = '#ECFEFF';
          ctx.fillText(roiTag, rx + accentW + padX, tagY + 13 / zoom);
          ctx.restore();
        }
      }

      // 4.9 Multi-ROI deep-learning training frames
      if (trainingRois.length > 0 && !isRawSource && !isCropPreview) {
        drawTrainingRoiOverlays(ctx, trainingRois, activeTrainingRoiId, zoom);
      }

      // 5. Calibrated physical scale bar — strictly anchored to bottom-right corner of the image
      ctx.save();
      // Reset explicitly to exact image-space transform so scale bar can never drift off image bottom-right
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.translate(originX, originY);
      ctx.scale(zoom, zoom);
      drawAnchoredScaleBar(
        ctx,
        viewWidth,
        viewHeight,
        specimen.calibration.pixelSize,
        specimen.calibration.spaceUnit,
        zoom
      );
      ctx.restore();

      ctx.restore();
    };

    render(performance.now());

    // Drive smooth 60fps highlight animation only while a fiber is selected and overlay is visible
    if (selectedFiberAxis && showOverlay && !isRawSource && !isCropPreview) {
      const tick = (ts: number) => {
        render(ts);
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    }

    const ro = new ResizeObserver(() => render(performance.now()));
    ro.observe(container);
    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [
    baseImageCanvas,
    specimen,
    result,
    zoom,
    pan,
    showOverlay,
    showOverlayLabels,
    showOverlayFill,
    occludedDisplayMode,
    contourStyle,
    smoothedShapeContours,
    overlayOpacity,
    maskFillOpacity,
    overlayStyleMode,
    selectedObjectId,
    selectedObjectIds,
    selectedFiberAxis,
    splitCompareOn,
    splitRatio,
    peekOriginal,
    rawCompareCanvas,
    strokes,
    liveStroke,
    hoveredEraseStrokeId,
    hoverSegPreview,
    samSensitivity,
    sensWheelFlash,
    hoveredRefineProposal,
    lockedRefineProposal,
    brushClassId,
    prompts,
    displayedPromptContours,
    measurements,
    activeDragLine,
    liveCalSnap,
    hoverCalSnap,
    manualCalLine,
    roi,
    trainingRois,
    activeTrainingRoiId,
    activeDragRoi,
    showLowConfHighlight,
    visibleLowConfSegments,
    hoveredLowConfId,
    activeCorrectionSegId,
    toolMode,
    isRawSource,
    isCropPreview,
    hasBuiltInBarCrop,
    pendingCropDraft,
    viewWidth,
    viewHeight,
    lang,
    darkMode,
    classificationEnabled,
    neighborColorMap,
    objectById,
  ]);

  // Register PNG snapshot callback for HTML Report export
  useEffect(() => {
    if (!onRegisterSnapshot) return;
    onRegisterSnapshot(() => canvasRef.current?.toDataURL('image/png'));
  }, [onRegisterSnapshot]);

  const recomputeHoverSegAt = (ix: number, iy: number, sens: number) => {
    const maxYBound =
      specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
        ? specimen.calibration.cropRows
        : specimen.height;
    if (ix < 0 || ix >= specimen.width || iy < 0 || iy >= maxYBound) {
      setHoverSegPreview(null);
      return;
    }
    const segGray =
      effectiveGray ?? (showFluo && specimen.fluoGray ? specimen.fluoGray : specimen.gray);
    const preview = segmentObjectAtPoint(segGray, specimen.width, specimen.height, ix, iy, {
      cropRows: specimen.calibration.cropRows,
      roi,
      pixelSize: specimen.calibration.pixelSize,
      spaceUnit: specimen.calibration.spaceUnit,
      sensitivity: sens,
    });
    setHoverSegPreview(preview);
  };

  const updateSamSensitivity = (nextRaw: number, anchorPt?: [number, number] | null, flash = true) => {
    const clamped = Number(Math.max(0.3, Math.min(2.4, Math.round(nextRaw * 20) / 20)).toFixed(2));
    samSensitivityRef.current = clamped;
    setSamSensitivity(clamped);
    if (flash) {
      setSensWheelFlash(true);
      if (sensFlashTimerRef.current !== null) {
        window.clearTimeout(sensFlashTimerRef.current);
      }
      sensFlashTimerRef.current = window.setTimeout(() => {
        setSensWheelFlash(false);
        sensFlashTimerRef.current = null;
      }, 1150);
    }
    if (toolMode === 'smart_gt' || toolMode === 'measure_object') {
      const pt = anchorPt ?? lastHoverImgPtRef.current;
      if (pt) {
        recomputeHoverSegAt(pt[0], pt[1], clamped);
      }
    }
  };

  // Pointer interaction handlers
  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const steps = e.deltaY < 0 ? 1 : -1;

    // 1. Shift+Wheel adjusts overlay opacity directly
    if (e.shiftKey && !e.altKey && !e.ctrlKey && !e.metaKey) {
      if (onOpacityWheel) {
        onOpacityWheel(steps);
      } else {
        setOverlayOpacity((a) => Number(Math.max(0.1, Math.min(1, a + steps * 0.08)).toFixed(2)));
      }
      return;
    }

    // 2. Smart Click GT & Smart Click Measure local boundary scrub
    if (
      (toolMode === 'smart_gt' || toolMode === 'measure_object') &&
      !e.ctrlKey &&
      !e.metaKey &&
      !e.altKey
    ) {
      const pt = clientToImage(e.clientX, e.clientY) ?? lastHoverImgPtRef.current;
      if (pt) lastHoverImgPtRef.current = pt;
      const step = e.shiftKey ? 0.15 : 0.05;
      const delta = e.deltaY < 0 ? step : -step;
      updateSamSensitivity(samSensitivityRef.current + delta, pt, true);
      return;
    }

    // 3. Alt+Wheel (or plain Wheel when Wheel-Threshold mode T is active; Ctrl+Wheel always zooms)
    if ((e.altKey || wheelThresholdMode) && !e.ctrlKey && !e.metaKey && onThresholdWheel) {
      onThresholdWheel(steps, e.shiftKey);
      return;
    }

    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    setZoom((z) => Number(Math.max(0.25, Math.min(8, z * factor)).toFixed(3)));
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    const pt = clientToImage(e.clientX, e.clientY);
    if (!pt) return;
    const [ix, iy] = pt;

    // Dragging the Before/After split curtain divider takes priority when near the yellow line
    if (splitCompareOn && e.button === 0) {
      const splitX = specimen.width * splitRatio;
      if (Math.abs(ix - splitX) <= 14 / zoom) {
        draggingSplitRef.current = true;
        setIsDragging(true);
        return;
      }
    }

    const maxY = specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
      ? specimen.calibration.cropRows
      : specimen.height;
    const inBounds = ix >= 0 && ix <= specimen.width && iy >= 0 && iy <= maxY;

    // Middle mouse button in smart_gt / measure_object: drag vertically to scrub boundary threshold, or middle-click to reset 1.0
    if (e.button === 1 && (toolMode === 'smart_gt' || toolMode === 'measure_object')) {
      e.preventDefault();
      const anchor: [number, number] = inBounds
        ? [ix, iy]
        : (lastHoverImgPtRef.current ?? [ix, iy]);
      lastHoverImgPtRef.current = anchor;
      middleSensDragRef.current = {
        startY: e.clientY,
        startSens: samSensitivityRef.current,
        anchorPt: anchor,
        moved: false,
      };
      setIsDragging(true);
      return;
    }

    if (toolMode === 'roi' || toolMode === 'train_roi') {
      const cx = Math.max(0, Math.min(specimen.width, ix));
      const cy = Math.max(0, Math.min(maxY, iy));
      setActiveDragRoi({ p1: [cx, cy], p2: [cx, cy] });
      setIsDragging(true);
      return;
    }

    if (toolMode === 'boundary_refine') {
      if (e.button !== 0 || !inBounds || !result || isRawSource || isCropPreview) return;
      const hit = findSegmentAtPoint(ix, iy);
      if (!hit) {
        if (lockedRefineProposal) setLockedRefineProposal(null);
        return;
      }
      const proposal = computeRefineForShape(hit.shape, hit.obj);
      if (!proposal) return;
      // Clicking the already-locked segment or double-clicking directly confirms & applies
      if (
        (lockedRefineProposal && lockedRefineProposal.shapeId === proposal.shapeId) ||
        e.detail >= 2
      ) {
        handleConfirmBoundaryRefine(proposal);
      } else {
        setLockedRefineProposal(proposal);
        setHoveredRefineProposal(proposal);
      }
      return;
    }

    if (toolMode === 'smart_gt' || toolMode === 'measure_object') {
      if (e.button !== 0 || !inBounds) return;
      const segGray = effectiveGray ?? (showFluo && specimen.fluoGray ? specimen.fluoGray : specimen.gray);
      const seg = segmentObjectAtPoint(segGray, specimen.width, specimen.height, ix, iy, {
        cropRows: specimen.calibration.cropRows,
        roi,
        pixelSize: specimen.calibration.pixelSize,
        spaceUnit: specimen.calibration.spaceUnit,
        sensitivity: samSensitivityRef.current,
      });
      if (!seg) return;
      if (toolMode === 'smart_gt') {
        onAddStroke({
          id: `sam_gt_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
          classId: brushClassId,
          radius: 4,
          points: [[seg.cx, seg.cy]],
          polygon: seg.points,
          holes: seg.holes.length > 0 ? seg.holes : undefined,
          areaPx: seg.areaPx,
          source: 'sam_click',
        });
      } else {
        onAddMeasurement({
          id: `m_obj_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
          kind: 'object',
          p1: seg.metrics.majorAxis[0],
          p2: seg.metrics.majorAxis[1],
          lengthPhys: seg.metrics.lengthPhys,
          unit: specimen.calibration.spaceUnit,
          objectMetrics: seg.metrics,
        });
      }
      return;
    }

    if (toolMode === 'prompt_pos' || toolMode === 'prompt_neg') {
      if (!inBounds) return;
      onAddPrompt({
        id: `pt_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
        x: ix,
        y: iy,
        positive: toolMode === 'prompt_pos',
      });
      return;
    }

    if (toolMode === 'erase_stroke') {
      if (e.button !== 0 || !inBounds) return;
      const hitTol = Math.max(8, 12 / zoom);
      for (let i = strokes.length - 1; i >= 0; i--) {
        const st = strokes[i];
        if (st.polygon && st.polygon.length >= 3 && pointInPolygon(ix, iy, st.polygon, st.holes)) {
          onDeleteStroke(st.id);
          setHoveredEraseStrokeId(null);
          return;
        }
        const tol = Math.max(hitTol, st.radius + 4 / zoom);
        if (st.points.some(([sx, sy]) => Math.hypot(ix - sx, iy - sy) <= tol)) {
          onDeleteStroke(st.id);
          setHoveredEraseStrokeId(null);
          return;
        }
      }
      return;
    }

    if (toolMode === 'brush') {
      if (!inBounds) return;
      const st: AnnotationStroke = {
        id: `st_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
        classId: brushClassId,
        radius: brushRadius,
        points: [[ix, iy]],
        source: 'brush',
      };
      activeStrokeRef.current = st;
      setLiveStroke(st);
      setIsDragging(true);
      return;
    }

    if (toolMode === 'calibrate_line') {
      // Allow tracing directly over the info bar / scale bar across the entire uncropped frame
      const cx = Math.max(0, Math.min(viewWidth, ix));
      const cy = Math.max(0, Math.min(viewHeight, iy));
      const startSnap = !e.altKey
        ? snapSinglePointToScaleBarEdge(calibrationGray, viewWidth, viewHeight, [cx, cy])
        : { snapped: false, point: [cx, cy] as [number, number] };
      const p1: [number, number] = startSnap.snapped ? startSnap.point : [cx, cy];
      calStartSnappedRef.current = startSnap.snapped;
      setHoverCalSnap(null);
      setActiveDragLine({ p1, p2: p1 });
      setLiveCalSnap(null);
      setIsDragging(true);
      return;
    }

    if (toolMode === 'measure_line' || toolMode === 'measure_profile') {
      if (!inBounds) return;
      setActiveDragLine({ p1: [ix, iy], p2: [ix, iy] });
      setIsDragging(true);
      return;
    }

    // Pan mode: also check if clicking near a detected object
    setIsDragging(true);
    dragStartRef.current = { clientX: e.clientX, clientY: e.clientY, panX: pan.x, panY: pan.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    const pt = clientToImage(e.clientX, e.clientY);
    if (pt) {
      const [ix, iy] = pt;
      const rx = Math.floor(ix);
      const ry = Math.floor(iy);
      if (rx >= 0 && rx < specimen.width && ry >= 0 && ry < specimen.height) {
        const arr = effectiveGray ?? (showFluo && specimen.fluoGray ? specimen.fluoGray : specimen.gray);
        setCursorInfo({ x: ix, y: iy, intensity: arr[ry * specimen.width + rx] });
      } else {
        setCursorInfo(null);
      }

      // Live SAM hover boundary refinement preview when hovering over segmented objects
      if (
        !isDragging &&
        toolMode === 'boundary_refine' &&
        !lockedRefineProposal &&
        result &&
        !isRawSource &&
        !isCropPreview
      ) {
        const hit = findSegmentAtPoint(ix, iy);
        if (!hit) {
          if (hoveredRefineProposal !== null) setHoveredRefineProposal(null);
        } else if (hoveredRefineProposal?.shapeId !== hit.shape.id) {
          const prop = computeRefineForShape(hit.shape, hit.obj);
          setHoveredRefineProposal(prop);
        }
      }

      // Middle-button vertical drag scrubs boundary threshold continuously around anchored point
      if (middleSensDragRef.current) {
        const dy = middleSensDragRef.current.startY - e.clientY;
        if (Math.abs(dy) >= 3) {
          middleSensDragRef.current.moved = true;
          const nextSens = middleSensDragRef.current.startSens + dy * 0.008;
          const now = performance.now();
          if (now - lastHoverSegTimeRef.current >= 32) {
            lastHoverSegTimeRef.current = now;
            updateSamSensitivity(nextSens, middleSensDragRef.current.anchorPt, true);
          }
        }
        return;
      }

      // Live pre-drag magnetic start-endpoint detection in calibrate_line mode
      if (!isDragging && toolMode === 'calibrate_line') {
        const cx = Math.max(0, Math.min(viewWidth, ix));
        const cy = Math.max(0, Math.min(viewHeight, iy));
        if (e.altKey) {
          if (hoverCalSnap) setHoverCalSnap(null);
        } else {
          const edge = snapSinglePointToScaleBarEdge(calibrationGray, viewWidth, viewHeight, [cx, cy]);
          setHoverCalSnap(edge.snapped ? { point: edge.point } : null);
        }
      } else if (hoverCalSnap) {
        setHoverCalSnap(null);
      }

      // Live SAM hover boundary preview for Smart Click GT & Smart Click Measure (throttled ~45ms)
      if (!isDragging && (toolMode === 'smart_gt' || toolMode === 'measure_object')) {
        const maxYBound =
          specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
            ? specimen.calibration.cropRows
            : specimen.height;
        const insideWork = ix >= 0 && ix < specimen.width && iy >= 0 && iy < maxYBound;
        if (!insideWork) {
          lastHoverImgPtRef.current = null;
          if (hoverSegPreview) setHoverSegPreview(null);
        } else {
          lastHoverImgPtRef.current = [ix, iy];
          const now = performance.now();
          if (now - lastHoverSegTimeRef.current >= 45) {
            lastHoverSegTimeRef.current = now;
            recomputeHoverSegAt(ix, iy, samSensitivityRef.current);
          }
        }
      }

      // Hover hit-test annotation strokes in erase_stroke mode
      if (!isDragging && toolMode === 'erase_stroke' && strokes.length > 0) {
        const hitTol = Math.max(8, 12 / zoom);
        let hitStrokeId: string | null = null;
        for (let i = strokes.length - 1; i >= 0; i--) {
          const st = strokes[i];
          if (st.polygon && st.polygon.length >= 3 && pointInPolygon(ix, iy, st.polygon, st.holes)) {
            hitStrokeId = st.id;
            break;
          }
          const tol = Math.max(hitTol, st.radius + 4 / zoom);
          if (st.points.some(([sx, sy]) => Math.hypot(ix - sx, iy - sy) <= tol)) {
            hitStrokeId = st.id;
            break;
          }
        }
        if (hitStrokeId !== hoveredEraseStrokeId) setHoveredEraseStrokeId(hitStrokeId);
      } else if (hoveredEraseStrokeId !== null) {
        setHoveredEraseStrokeId(null);
      }

      // Hover hit-test subtle red low-confidence boxes in pan mode
      if (!isDragging && toolMode === 'pan' && showOverlay && showLowConfHighlight && !isRawSource && !isCropPreview && visibleLowConfSegments.length > 0) {
        let hitId: string | null = null;
        let smallestArea = Infinity;
        for (const seg of visibleLowConfSegments) {
          const { x, y, width: bw, height: bh } = seg.bbox;
          if (ix >= x && ix <= x + bw && iy >= y && iy <= y + bh) {
            const area = bw * bh;
            if (area < smallestArea) {
              smallestArea = area;
              hitId = seg.id;
            }
          }
        }
        if (hitId !== hoveredLowConfId) setHoveredLowConfId(hitId);
      } else if (hoveredLowConfId !== null) {
        setHoveredLowConfId(null);
      }

      if (draggingSplitRef.current) {
        const nextRatio = Math.max(0.05, Math.min(0.95, ix / Math.max(1, specimen.width)));
        setSplitRatio(nextRatio);
        return;
      }

      if (isDragging) {
        if ((toolMode === 'roi' || toolMode === 'train_roi') && activeDragRoi) {
          const maxY = specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
            ? specimen.calibration.cropRows
            : specimen.height;
          const cx = Math.max(0, Math.min(specimen.width, ix));
          const cy = Math.max(0, Math.min(maxY, iy));
          setActiveDragRoi({ ...activeDragRoi, p2: [cx, cy] });
          return;
        }
        if (toolMode === 'brush' && activeStrokeRef.current) {
          const prev = activeStrokeRef.current.points[activeStrokeRef.current.points.length - 1];
          if (Math.hypot(ix - prev[0], iy - prev[1]) >= 2) {
            activeStrokeRef.current = {
              ...activeStrokeRef.current,
              points: [...activeStrokeRef.current.points, [ix, iy]],
            };
            setLiveStroke(activeStrokeRef.current);
          }
          return;
        }
        if (toolMode === 'calibrate_line' && activeDragLine) {
          const cx = Math.max(0, Math.min(viewWidth, ix));
          let cy = Math.max(0, Math.min(viewHeight, iy));
          // Auto-snap strictly horizontal when tracing a horizontal scale bar (within 6px vertical drift)
          if (Math.abs(cy - activeDragLine.p1[1]) <= 6 && Math.abs(cx - activeDragLine.p1[0]) >= 12) {
            cy = activeDragLine.p1[1];
          }
          const nextLine: { p1: [number, number]; p2: [number, number] } = {
            p1: activeDragLine.p1,
            p2: [cx, cy],
          };
          setActiveDragLine(nextLine);
          if (!e.altKey && Math.hypot(cx - nextLine.p1[0], cy - nextLine.p1[1]) >= 8) {
            const snap = snapManualLineToScaleBar(
              calibrationGray,
              viewWidth,
              viewHeight,
              nextLine.p1,
              nextLine.p2
            );
            setLiveCalSnap(
              snap.snapped
                ? {
                    p1: snap.p1,
                    p2: snap.p2,
                    lengthPx: snap.lengthPx,
                    startSnapped: snap.startSnapped ?? calStartSnappedRef.current,
                    endSnapped: snap.endSnapped,
                  }
                : null
            );
          } else {
            setLiveCalSnap(null);
          }
          return;
        }
        if ((toolMode === 'measure_line' || toolMode === 'measure_profile') && activeDragLine) {
          setActiveDragLine({ ...activeDragLine, p2: [ix, iy] });
          return;
        }
      }
    }

    if (isDragging && toolMode === 'pan' && dragStartRef.current) {
      const dx = e.clientX - dragStartRef.current.clientX;
      const dy = e.clientY - dragStartRef.current.clientY;
      setPan({ x: dragStartRef.current.panX + dx, y: dragStartRef.current.panY + dy });
    }
  };

  const handleMouseUp = (e: React.MouseEvent) => {
    if (middleSensDragRef.current) {
      const drag = middleSensDragRef.current;
      middleSensDragRef.current = null;
      setIsDragging(false);
      if (!drag.moved) {
        updateSamSensitivity(1.0, drag.anchorPt, true);
      }
      return;
    }

    if ((toolMode === 'roi' || toolMode === 'train_roi') && activeDragRoi) {
      const maxY = specimen.calibration.cropRows && specimen.calibration.cropRows < specimen.height
        ? specimen.calibration.cropRows
        : specimen.height;
      const x0 = Math.max(0, Math.min(specimen.width - 1, Math.round(Math.min(activeDragRoi.p1[0], activeDragRoi.p2[0]))));
      const y0 = Math.max(0, Math.min(maxY - 1, Math.round(Math.min(activeDragRoi.p1[1], activeDragRoi.p2[1]))));
      const x1 = Math.max(0, Math.min(specimen.width, Math.round(Math.max(activeDragRoi.p1[0], activeDragRoi.p2[0]))));
      const y1 = Math.max(0, Math.min(maxY, Math.round(Math.max(activeDragRoi.p1[1], activeDragRoi.p2[1]))));
      const w = x1 - x0;
      const h = y1 - y0;
      if (w >= 16 && h >= 16) {
        if (toolMode === 'train_roi') {
          onAddTrainingRoi?.({ x: x0, y: y0, width: w, height: h });
        } else {
          onChangeRoi({ x: x0, y: y0, width: w, height: h });
          onChangeToolMode('pan');
        }
      }
      setActiveDragRoi(null);
      setIsDragging(false);
      return;
    }

    if (toolMode === 'brush' && activeStrokeRef.current) {
      const finalized = tryConvertStrokeToClosedPolygon(activeStrokeRef.current, brushAutoFill);
      onAddStroke(finalized);
      activeStrokeRef.current = null;
      setLiveStroke(null);
      setIsDragging(false);
      return;
    }

    if (toolMode === 'calibrate_line' && activeDragLine) {
      const { p1, p2 } = activeDragLine;
      const rawDistPx = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
      if (rawDistPx >= 6 && onSetManualCalLine) {
        const snap = !e.altKey
          ? snapManualLineToScaleBar(calibrationGray, viewWidth, viewHeight, p1, p2)
          : { snapped: false, p1, p2, lengthPx: Number(rawDistPx.toFixed(1)) };
        onSetManualCalLine({
          p1: snap.p1,
          p2: snap.p2,
          lengthPx: snap.lengthPx,
          snapped: snap.snapped || calStartSnappedRef.current,
        });
        onChangeToolMode('pan');
      }
      calStartSnappedRef.current = false;
      setHoverCalSnap(null);
      setActiveDragLine(null);
      setLiveCalSnap(null);
      setIsDragging(false);
      return;
    }

    if ((toolMode === 'measure_line' || toolMode === 'measure_profile') && activeDragLine) {
      const { p1, p2 } = activeDragLine;
      const distPx = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
      if (distPx >= 4) {
        const lengthPhys = distPx * specimen.calibration.pixelSize;
        let profile: ManualMeasurement['profile'];
        if (toolMode === 'measure_profile') {
          const grayArr = effectiveGray ?? specimen.gray;
          profile = analyzeLineProfileLayers(
            grayArr,
            specimen.width,
            specimen.height,
            p1,
            p2,
            specimen.calibration.pixelSize
          );
        }

        onAddMeasurement({
          id: `m_${Date.now()}`,
          kind: toolMode === 'measure_profile' ? 'profile' : 'line',
          p1,
          p2,
          lengthPhys: Number(lengthPhys.toFixed(2)),
          unit: specimen.calibration.spaceUnit,
          profile,
        });
      }
      setActiveDragLine(null);
      setIsDragging(false);
      return;
    }

    // Check if it was a click (not pan drag) to select object on canvas
    if (toolMode === 'pan' && dragStartRef.current && result) {
      const moved = Math.hypot(
        e.clientX - dragStartRef.current.clientX,
        e.clientY - dragStartRef.current.clientY
      );
      if (moved < 5) {
        const pt = clientToImage(e.clientX, e.clientY);
        if (pt) {
          // 1. Direct click on a subtle red low-confidence box triggers manual correction immediately
          if (showOverlay && showLowConfHighlight && !isRawSource && !isCropPreview && visibleLowConfSegments.length > 0) {
            let hitSeg: LowConfidenceSegment | null = null;
            let smallestArea = Infinity;
            for (const seg of visibleLowConfSegments) {
              const { x, y, width: bw, height: bh } = seg.bbox;
              if (pt[0] >= x && pt[0] <= x + bw && pt[1] >= y && pt[1] <= y + bh) {
                const area = bw * bh;
                if (area < smallestArea) {
                  smallestArea = area;
                  hitSeg = seg;
                }
              }
            }
            if (hitSeg) {
              onTriggerLowConfCorrection(hitSeg);
              dragStartRef.current = null;
              setIsDragging(false);
              return;
            }
          }

          if (activeCorrectionSeg) {
            onTriggerLowConfCorrection(null);
          }

          let bestId: number | null = null;
          let bestDist = 26 / zoom;
          const distToSeg = (
            px: number,
            py: number,
            x1: number,
            y1: number,
            x2: number,
            y2: number
          ) => {
            const dx = x2 - x1;
            const dy = y2 - y1;
            const l2 = dx * dx + dy * dy;
            if (l2 < 1e-6) return Math.hypot(px - x1, py - y1);
            const tProj = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / l2));
            return Math.hypot(px - (x1 + tProj * dx), py - (y1 + tProj * dy));
          };
          for (const obj of result.objects) {
            if (obj.occluded && occludedDisplayMode === 'hide') continue;
            let d = Math.hypot(obj.x - pt[0], obj.y - pt[1]);
            if (obj.kind === 'fibre') {
              const axis = result.shapes.find(
                (s) => s.id === `fib_axis_${obj.id}` && s.points.length >= 2
              );
              if (axis) {
                const p0 = axis.points[0];
                const p1 = axis.points[axis.points.length - 1];
                d = Math.min(d, distToSeg(pt[0], pt[1], p0[0], p0[1], p1[0], p1[1]));
              }
            }
            if (d < bestDist) {
              bestDist = d;
              bestId = obj.id;
            }
          }
          if (bestId !== null && onToggleSelectObject) {
            onToggleSelectObject(bestId, e.shiftKey);
          } else {
            onSelectObject(bestId === selectedObjectId ? null : bestId);
          }
        }
      }
    }

    draggingSplitRef.current = false;
    dragStartRef.current = null;
    setIsDragging(false);
  };

  const toolGroups: Array<Array<{ id: ToolMode; icon: typeof MousePointer2; labelKey: string }>> = [
    [{ id: 'pan', icon: MousePointer2, labelKey: 'tool_pan' }],
    [
      { id: 'calibrate_line', icon: MoveHorizontal, labelKey: 'tool_calibrate_line' },
      { id: 'roi', icon: Crop, labelKey: 'tool_roi' },
    ],
    [
      { id: 'measure_line', icon: Ruler, labelKey: 'tool_line' },
      { id: 'measure_profile', icon: Activity, labelKey: 'tool_profile' },
      { id: 'measure_object', icon: ScanSearch, labelKey: 'tool_measure_object' },
    ],
    [
      { id: 'smart_gt', icon: Wand2, labelKey: 'tool_smart_gt' },
      { id: 'prompt_pos', icon: PlusCircle, labelKey: 'tool_prompt_pos' },
      { id: 'prompt_neg', icon: MinusCircle, labelKey: 'tool_prompt_neg' },
      { id: 'brush', icon: Brush, labelKey: 'tool_brush' },
      { id: 'erase_stroke', icon: Eraser, labelKey: 'tool_erase_stroke' },
      { id: 'boundary_refine', icon: Sparkles, labelKey: 'tool_boundary_refine' },
    ],
  ];

  // Right-click on canvas to quickly delete the nearest manual measurement, prompt, or GT annotation
  const handleContextMenu = (e: React.MouseEvent) => {
    const pt = clientToImage(e.clientX, e.clientY);
    if (!pt) return;
    const [ix, iy] = pt;
    const hitTol = 14 / zoom;

    // 1. Check SAM prompt points
    for (let i = prompts.length - 1; i >= 0; i--) {
      const p = prompts[i];
      if (Math.hypot(ix - p.x, iy - p.y) <= hitTol) {
        e.preventDefault();
        onDeletePrompt(p.id);
        return;
      }
    }

    // 2. Check manual measurements (clicked object polygons & line/profile segments)
    const pointToSegDist = (
      px: number,
      py: number,
      x1: number,
      y1: number,
      x2: number,
      y2: number
    ) => {
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len2 = dx * dx + dy * dy;
      if (len2 < 1e-6) return Math.hypot(px - x1, py - y1);
      const tProj = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len2));
      return Math.hypot(px - (x1 + tProj * dx), py - (y1 + tProj * dy));
    };
    for (let i = measurements.length - 1; i >= 0; i--) {
      const m = measurements[i];
      if (
        m.kind === 'object' &&
        m.objectMetrics &&
        pointInPolygon(ix, iy, m.objectMetrics.polygon, m.objectMetrics.holes)
      ) {
        e.preventDefault();
        onDeleteMeasurement(m.id);
        return;
      }
      if (pointToSegDist(ix, iy, m.p1[0], m.p1[1], m.p2[0], m.p2[1]) <= hitTol) {
        e.preventDefault();
        onDeleteMeasurement(m.id);
        return;
      }
    }

    // 3. Check GT polygons & brush strokes
    for (let i = strokes.length - 1; i >= 0; i--) {
      const st = strokes[i];
      if (st.polygon && st.polygon.length >= 3 && pointInPolygon(ix, iy, st.polygon, st.holes)) {
        e.preventDefault();
        onDeleteStroke(st.id);
        return;
      }
      const tol = Math.max(hitTol, st.radius + 4 / zoom);
      if (st.points.some(([sx, sy]) => Math.hypot(ix - sx, iy - sy) <= tol)) {
        e.preventDefault();
        onDeleteStroke(st.id);
        return;
      }
    }
  };

  const totalManualItems = measurements.length + prompts.length + strokes.length;

  const cursorClass =
    toolMode === 'pan'
      ? hoveredLowConfId
        ? 'cursor-pointer'
        : isDragging
        ? 'cursor-grabbing'
        : 'cursor-grab'
      : 'cursor-crosshair';

  const importRep = specimen.importReport;
  const lutModified = Math.abs(contrast - 1) > 0.01 || Math.abs(brightness) > 0.5;

  return (
    <div className="relative flex-1 min-h-0 bg-[#EEF2F6] dark:bg-[#070A12] flex flex-col overflow-hidden select-none">
      {/* Docked Napari-style Display & Active-Tool Toolbar (never floats over image pixels) */}
      {!(effectiveCompareStagesOn && result && result.stepPreviews.length > 0) && (
        <div className="h-9 shrink-0 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0B0E17] px-2.5 flex items-center justify-between gap-2 z-20 relative">
          {/* Left: Contextual Active-Tool Micro-Controls (strictly non-duplicative) */}
          <div className="flex items-center gap-2 min-w-0 overflow-x-auto text-[11px]">
            {toolMode === 'smart_gt' || toolMode === 'measure_object' ? (
              <>
                <span className="font-semibold text-blue-700 dark:text-cyan-300 flex items-center gap-1 whitespace-nowrap shrink-0">
                  {toolMode === 'smart_gt' ? (
                    <Wand2 className="w-3.5 h-3.5" />
                  ) : (
                    <ScanSearch className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {toolMode === 'smart_gt'
                      ? lang === 'zh'
                        ? 'SAM 点选'
                        : 'SAM Click'
                      : lang === 'zh'
                      ? '单颗粒测算'
                      : 'Click Measure'}
                  </span>
                </span>
                <label
                  className={`flex items-center gap-1.5 font-mono border-l border-slate-200 dark:border-slate-800 pl-2 shrink-0 ${
                    sensWheelFlash
                      ? 'text-amber-600 dark:text-amber-300 font-semibold'
                      : 'text-slate-600 dark:text-slate-400'
                  }`}
                  title={
                    lang === 'zh'
                      ? '滚轮微调边界松紧，Ctrl+滚轮缩放画布'
                      : 'Scroll wheel adjusts boundary sensitivity; Ctrl+Wheel zooms'
                  }
                >
                  <span className="tabular-nums">
                    {lang === 'zh' ? '敏感度' : 'Sens'} {samSensitivity.toFixed(2)}
                  </span>
                  <input
                    type="range"
                    min={0.3}
                    max={2.4}
                    step={0.05}
                    value={samSensitivity}
                    onChange={(e) => updateSamSensitivity(Number(e.target.value), null, false)}
                    className="w-16 accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                  {Math.abs(samSensitivity - 1.0) > 0.01 && (
                    <button
                      type="button"
                      onClick={() => updateSamSensitivity(1.0, null, true)}
                      className="px-1 rounded border border-slate-300 dark:border-slate-700 text-[10px] hover:border-blue-500 dark:hover:border-cyan-400 cursor-pointer"
                    >
                      1.0
                    </button>
                  )}
                </label>
                {toolMode === 'smart_gt' && strokes.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onDeleteStroke(strokes[strokes.length - 1].id)}
                    className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Undo2 className="w-3 h-3" />
                    <span>{lang === 'zh' ? '撤销' : 'Undo'}</span>
                  </button>
                )}
                {toolMode === 'measure_object' && measurements.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onDeleteMeasurement(measurements[measurements.length - 1].id)}
                    className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Undo2 className="w-3 h-3" />
                    <span>{lang === 'zh' ? '撤销' : 'Undo'}</span>
                  </button>
                )}
              </>
            ) : toolMode === 'prompt_pos' || toolMode === 'prompt_neg' ? (
              <>
                <span className="text-emerald-700 dark:text-emerald-400 font-mono font-semibold whitespace-nowrap shrink-0">
                  SAM · {prompts.length} {lang === 'zh' ? '提示点' : 'pts'}
                </span>
                <label className="flex items-center gap-1.5 font-mono text-slate-600 dark:text-slate-400 border-l border-slate-200 dark:border-slate-800 pl-2 shrink-0">
                  <span>{samSensitivity.toFixed(1)}</span>
                  <input
                    type="range"
                    min={0.5}
                    max={1.6}
                    step={0.1}
                    value={samSensitivity}
                    onChange={(e) => setSamSensitivity(Number(e.target.value))}
                    className="w-14 accent-emerald-600 dark:accent-emerald-400 cursor-pointer"
                  />
                </label>
                {promptContours.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      for (const seg of promptContours) {
                        onAddStroke({
                          id: `sam_gt_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`,
                          classId: brushClassId,
                          radius: 4,
                          points: [[seg.cx, seg.cy]],
                          polygon: seg.points,
                          holes: seg.holes.length > 0 ? seg.holes : undefined,
                          areaPx: seg.areaPx,
                          source: 'sam_click',
                        });
                      }
                      onClearPrompts();
                    }}
                    className="h-6 px-2 rounded border border-blue-500/60 dark:border-cyan-500/60 bg-blue-50 dark:bg-cyan-500/15 text-blue-700 dark:text-cyan-200 font-semibold whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {lang === 'zh' ? '转为分割标注' : 'Save Mask'}
                  </button>
                )}
                {prompts.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onDeletePrompt(prompts[prompts.length - 1].id)}
                    className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Undo2 className="w-3 h-3" />
                    <span>{lang === 'zh' ? '撤销' : 'Undo'}</span>
                  </button>
                )}
              </>
            ) : toolMode === 'brush' ? (
              <>
                <span className="font-semibold text-blue-700 dark:text-cyan-300 flex items-center gap-1 whitespace-nowrap shrink-0">
                  <Brush className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '手工画笔' : 'Brush'}</span>
                </span>
                <span className="font-mono text-slate-500 dark:text-slate-400 tabular-nums whitespace-nowrap shrink-0">
                  R={brushRadius}px · {lang === 'zh' ? (BRUSH_CLASS_COLORS[brushClassId]?.zh ?? '') : (BRUSH_CLASS_COLORS[brushClassId]?.en ?? '')}
                </span>
                <label className="flex items-center gap-1 border-l border-slate-200 dark:border-slate-800 pl-2 text-slate-600 dark:text-slate-300 cursor-pointer whitespace-nowrap shrink-0">
                  <input
                    type="checkbox"
                    checked={brushAutoFill}
                    onChange={(e) => setBrushAutoFill(e.target.checked)}
                    className="rounded border-slate-300 dark:border-slate-600 accent-blue-600 dark:accent-cyan-400 w-3 h-3 cursor-pointer"
                  />
                  <span>{lang === 'zh' ? '闭合自动填充' : 'Auto-Fill Loop'}</span>
                </label>
                {strokes.length > 0 && (
                  <button
                    type="button"
                    onClick={() => onDeleteStroke(strokes[strokes.length - 1].id)}
                    className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Undo2 className="w-3 h-3" />
                    <span>{lang === 'zh' ? '撤销上一笔' : 'Undo'}</span>
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    activeStrokeRef.current = null;
                    setLiveStroke(null);
                    setIsDragging(false);
                    onChangeToolMode('pan');
                  }}
                  title={lang === 'zh' ? '按 Esc 退出手工勾画' : 'Press Esc to exit drawing'}
                  className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-rose-400 hover:text-rose-600 dark:hover:text-rose-300 font-mono text-[10.5px] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {lang === 'zh' ? '退出 (Esc)' : 'Exit (Esc)'}
                </button>
              </>
            ) : toolMode === 'erase_stroke' ? (
              <>
                <span className="font-semibold text-rose-600 dark:text-rose-400 flex items-center gap-1 whitespace-nowrap shrink-0">
                  <Eraser className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '删除边界' : 'Erase Contour'}</span>
                </span>
                <span className="text-slate-500 dark:text-slate-400 truncate">
                  {lang === 'zh'
                    ? '单击画布上的误检轮廓或标注即可删除'
                    : 'Click any imported contour or annotation on canvas to delete it'}
                </span>
                <button
                  type="button"
                  onClick={() => onChangeToolMode('pan')}
                  className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-rose-400 font-mono text-[10.5px] whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {lang === 'zh' ? '退出 (Esc)' : 'Exit (Esc)'}
                </button>
              </>
            ) : toolMode === 'boundary_refine' ? (
              <>
                <span className="font-semibold text-emerald-700 dark:text-emerald-300 flex items-center gap-1 whitespace-nowrap shrink-0">
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>{lang === 'zh' ? '边界精修' : 'Refine'}</span>
                </span>
                <label className="flex items-center gap-1 font-mono text-slate-600 dark:text-slate-400 border-l border-slate-200 dark:border-slate-800 pl-2 shrink-0">
                  <span>{samSensitivity.toFixed(1)}</span>
                  <input
                    type="range"
                    min={0.5}
                    max={1.6}
                    step={0.1}
                    value={samSensitivity}
                    onChange={(e) => setSamSensitivity(Number(e.target.value))}
                    className="w-14 accent-emerald-600 dark:accent-emerald-400 cursor-pointer"
                  />
                </label>
                {activeRefineProposal ? (
                  <div className="flex items-center gap-1.5 border-l border-slate-200 dark:border-slate-800 pl-2 shrink-0">
                    <span className="font-mono text-slate-800 dark:text-slate-200 tabular-nums">
                      #{activeRefineProposal.objectId} ({activeRefineProposal.areaDeltaPct >= 0 ? '+' : ''}
                      {activeRefineProposal.areaDeltaPct.toFixed(1)}%)
                    </span>
                    <button
                      type="button"
                      onClick={() => handleConfirmBoundaryRefine(activeRefineProposal)}
                      className="h-6 px-2 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-semibold flex items-center gap-1 cursor-pointer"
                    >
                      <Check className="w-3 h-3" />
                      <span>{lang === 'zh' ? '确认' : 'Apply'}</span>
                    </button>
                    {lockedRefineProposal && (
                      <button
                        type="button"
                        onClick={() => setLockedRefineProposal(null)}
                        className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 cursor-pointer"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                ) : (
                  <span className="text-slate-500 dark:text-slate-400 truncate">
                    {lang === 'zh' ? '悬停目标预览，单击锁定' : 'Hover object, click to lock'}
                  </span>
                )}
              </>
            ) : toolMode === 'calibrate_line' ? (
              <div className="flex items-center gap-2 text-emerald-700 dark:text-emerald-300 font-medium truncate">
                <MoveHorizontal className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">
                  {lang === 'zh'
                    ? '沿比例尺拖拽描线，松开后在右侧输入物理长度'
                    : 'Drag along scale bar, then enter physical length on right'}
                </span>
                <button
                  type="button"
                  onClick={() => onChangeToolMode('pan')}
                  className="p-0.5 rounded border border-slate-300 dark:border-slate-700 text-slate-500 hover:text-slate-900 dark:hover:text-white cursor-pointer shrink-0"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            ) : toolMode === 'train_roi' ? (
              <div className="flex items-center gap-2 text-amber-700 dark:text-amber-300 font-medium truncate">
                <Crop className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">
                  {lang === 'zh'
                    ? `拖拽框选训练 ROI（已框选 ${trainingRois.length} 个）`
                    : `Drag to draw training ROI (${trainingRois.length} drawn)`}
                </span>
                <button
                  type="button"
                  onClick={() => onChangeToolMode('pan')}
                  className="p-0.5 rounded border border-slate-300 dark:border-slate-700 text-slate-500 hover:text-slate-900 dark:hover:text-white cursor-pointer shrink-0"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
            ) : toolMode === 'roi' || roi ? (
              <div className="flex items-center gap-1.5 font-mono text-blue-700 dark:text-cyan-300 shrink-0">
                <Crop className="w-3.5 h-3.5 shrink-0" />
                {roi ? (
                  <>
                    <span className="font-semibold tabular-nums">
                      ROI {roi.width}×{roi.height} px
                    </span>
                    {segmentedResultsRoi && (
                      <button
                        type="button"
                        onClick={() => {
                          onChangeRoi(segmentedResultsRoi);
                          if (toolMode === 'roi') onChangeToolMode('pan');
                        }}
                        className="h-6 px-1.5 rounded border border-blue-500/50 dark:border-cyan-500/50 bg-blue-50 dark:bg-cyan-500/15 font-sans text-[10.5px] font-medium cursor-pointer"
                      >
                        {lang === 'zh' ? '聚焦结果' : 'Focus'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        onChangeRoi(null);
                        if (toolMode === 'roi') onChangeToolMode('pan');
                      }}
                      className="h-6 px-1.5 rounded border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:text-rose-500 font-sans text-[10.5px] cursor-pointer"
                    >
                      {lang === 'zh' ? '清除' : 'Clear'}
                    </button>
                  </>
                ) : (
                  <span className="font-sans">
                    {lang === 'zh' ? '在图像上拖拽框选分析 ROI' : 'Drag on canvas to set analysis ROI'}
                  </span>
                )}
              </div>
            ) : (
              <div className="flex items-center gap-2 text-slate-600 dark:text-slate-400 font-mono truncate">
                <span className="text-slate-800 dark:text-slate-200 font-medium truncate">
                  {isRawSource
                    ? lang === 'zh'
                      ? '0. 原始图像'
                      : '0. Original'
                    : activePreview
                    ? `${result ? result.stepPreviews.findIndex((p) => p.stepId === activePreview.stepId) + 1 : 1}. ${
                        lang === 'zh' ? activePreview.labelZh : activePreview.labelEn
                      }`
                    : result
                    ? lang === 'zh'
                      ? '实时叠加视图'
                      : 'Live Overlay'
                    : lang === 'zh'
                    ? '原图预览（未执行分割）'
                    : 'Raw Preview'}
                </span>
                {!result && onRunActiveWorkflow && (
                  <button
                    type="button"
                    onClick={onRunActiveWorkflow}
                    className="h-6 px-2 rounded bg-blue-600 hover:bg-blue-700 dark:bg-cyan-500 dark:hover:bg-cyan-400 text-white dark:text-slate-950 font-sans font-semibold text-[11px] flex items-center gap-1 cursor-pointer shrink-0"
                  >
                    <Play className="w-3 h-3 fill-current" />
                    <span>{lang === 'zh' ? '执行分析' : 'Run Analysis'}</span>
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Right: Napari-style Unified Layer & Display Controls + Wheel Mode + Zoom */}
          <div className="flex items-center gap-1.5 shrink-0">
            {specimen.fluoRgba && (
              <button
                type="button"
                onClick={() => setShowFluo((v) => !v)}
                className={`h-6.5 px-2 rounded border text-[11px] font-medium transition-colors cursor-pointer ${
                  showFluo
                    ? 'border-emerald-500 bg-emerald-50 dark:bg-emerald-500/20 text-emerald-800 dark:text-emerald-300'
                    : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-700 dark:text-slate-300 hover:border-blue-500 dark:hover:border-cyan-400'
                }`}
              >
                {t('canvas_fluo_channel', lang)}
              </button>
            )}

            {totalManualItems > 0 && (
              <button
                ref={marksBtnRef}
                type="button"
                onClick={() => {
                  setShowMarksPanel((v) => !v);
                  setShowOverlayPanel(false);
                }}
                className={`h-6.5 px-2 rounded border text-[11px] font-mono font-medium flex items-center gap-1 transition-colors cursor-pointer ${
                  showMarksPanel
                    ? 'border-amber-500 bg-amber-50 dark:bg-amber-500/20 text-amber-800 dark:text-amber-300'
                    : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:border-blue-500 dark:hover:border-cyan-400'
                }`}
              >
                <Layers className="w-3 h-3 text-amber-600 dark:text-amber-400" />
                <span>{totalManualItems}</span>
              </button>
            )}

            {/* Unified Napari Layer & LUT Display Control (Zero Duplicate Sliders!) */}
            <div
              className={`h-6.5 rounded border flex items-center overflow-hidden text-[11px] ${
                showOverlayPanel || lutModified
                  ? 'border-blue-600 dark:border-cyan-500/70 bg-blue-50 dark:bg-cyan-500/15 text-blue-800 dark:text-cyan-200'
                  : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-800 dark:text-slate-200'
              }`}
            >
              <button
                type="button"
                onClick={() => setShowOverlay((v) => !v)}
                title={lang === 'zh' ? '显示 / 隐藏分割图层 (H)' : 'Toggle overlay visibility (H)'}
                className="h-full px-2 hover:bg-blue-100/70 dark:hover:bg-slate-800 font-medium flex items-center gap-1 cursor-pointer"
              >
                {showOverlay ? (
                  <Eye className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5 text-slate-400 dark:text-slate-500" />
                )}
                <span>{lang === 'zh' ? '图层显示' : 'Display'}</span>
              </button>
              <span className="w-px h-3.5 bg-slate-300 dark:bg-slate-700" />
              <button
                ref={overlayBtnRef}
                type="button"
                onClick={() => {
                  setShowOverlayPanel((v) => !v);
                  setShowMarksPanel(false);
                }}
                title={
                  lang === 'zh'
                    ? '统一图层与显示设置（轮廓、填充、文字、遮挡、透明度、对比度/亮度 LUT）'
                    : 'Unified layer & contrast controls (contours, fill, labels, occluded, opacity, LUT)'
                }
                className="h-full px-1.5 hover:bg-blue-100/70 dark:hover:bg-slate-800 flex items-center justify-center cursor-pointer"
              >
                <SlidersHorizontal className="w-3 h-3 mr-0.5 text-slate-500 dark:text-slate-400" />
                <ChevronDown className="w-3 h-3 text-slate-500 dark:text-slate-400" />
              </button>
            </div>

            {/* Wheel Mode Toggle (cleanly docked — zero collision!) */}
            {onToggleWheelThresholdMode && (
              <button
                type="button"
                onClick={onToggleWheelThresholdMode}
                title={
                  lang === 'zh'
                    ? '切换滚轮模式：画布缩放 / 调阈值 (T)'
                    : 'Toggle wheel mode: Zoom / Threshold (T)'
                }
                className={`h-6.5 px-2 rounded border text-[11px] font-mono whitespace-nowrap transition-colors cursor-pointer ${
                  wheelThresholdMode
                    ? 'border-blue-600 dark:border-cyan-400 bg-blue-50 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200 font-semibold'
                    : 'border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-blue-500 dark:hover:border-cyan-400'
                }`}
              >
                {wheelThresholdMode
                  ? lang === 'zh'
                    ? '滚轮:阈值'
                    : 'Wheel:Thr'
                  : lang === 'zh'
                  ? '滚轮:缩放'
                  : 'Wheel:Zoom'}
              </button>
            )}

            {/* Compact Zoom Controls */}
            <div className="h-6.5 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-900 flex items-center overflow-hidden text-[11px] font-mono text-slate-800 dark:text-slate-200">
              <button
                type="button"
                onClick={() => setZoom((z) => Number(Math.max(0.25, z / 1.2).toFixed(3)))}
                title={lang === 'zh' ? '缩小' : 'Zoom out'}
                className="h-full px-1.5 hover:bg-slate-200/70 dark:hover:bg-slate-800 cursor-pointer"
              >
                <ZoomOut className="w-3 h-3" />
              </button>
              <button
                type="button"
                onClick={fitToView}
                title={t('canvas_fit', lang)}
                className="h-full px-1.5 border-x border-slate-200 dark:border-slate-800 hover:bg-slate-200/70 dark:hover:bg-slate-800 flex items-center gap-1 tabular-nums cursor-pointer"
              >
                <Maximize2 className="w-2.5 h-2.5 opacity-70" />
                <span>{Math.round(zoom * 100)}%</span>
              </button>
              <button
                type="button"
                onClick={() => setZoom((z) => Number(Math.min(8, z * 1.2).toFixed(3)))}
                title={lang === 'zh' ? '放大' : 'Zoom in'}
                className="h-full px-1.5 hover:bg-slate-200/70 dark:hover:bg-slate-800 cursor-pointer"
              >
                <ZoomIn className="w-3 h-3" />
              </button>
            </div>
          </div>

          {/* Manual Measurements & Marks Popover */}
          {showMarksPanel && totalManualItems > 0 && (
            <div
              ref={marksPopoverRef}
              className="absolute right-2.5 top-10 z-30 w-68 max-h-80 overflow-y-auto p-3 rounded-md border border-slate-300 dark:border-slate-700 bg-white/98 dark:bg-[#0B0E17]/98 shadow-xl text-[11px] text-slate-800 dark:text-slate-200 space-y-2.5"
            >
              <div className="flex items-center justify-between pb-1.5 border-b border-slate-200 dark:border-slate-800">
                <span className="font-semibold text-slate-900 dark:text-slate-100">
                  {lang === 'zh' ? '画布标记管理' : 'Canvas Marks'}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onClearMeasurements();
                    onClearPrompts();
                    onClearStrokes();
                    setShowMarksPanel(false);
                  }}
                  className="px-1.5 py-0.5 rounded border border-rose-300 dark:border-rose-500/40 bg-rose-50 dark:bg-rose-500/10 text-rose-700 dark:text-rose-400 font-medium flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3 h-3" />
                  <span>{lang === 'zh' ? '全部清空' : 'Clear All'}</span>
                </button>
              </div>
              {measurements.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10.5px] font-mono text-amber-700 dark:text-amber-400 font-semibold">
                    <span>{lang === 'zh' ? `手动测量 (${measurements.length})` : `Measurements (${measurements.length})`}</span>
                    <button type="button" onClick={onClearMeasurements} className="text-slate-500 hover:text-rose-500 cursor-pointer">
                      {lang === 'zh' ? '清空' : 'Clear'}
                    </button>
                  </div>
                  {measurements.map((m, idx) => (
                    <div key={m.id} className="flex items-center justify-between gap-2 py-1 border-b border-slate-100 dark:border-slate-800/70 font-mono">
                      <span className="truncate text-slate-700 dark:text-slate-300 tabular-nums">
                        {m.kind === 'object' && m.objectMetrics
                          ? `#${idx + 1} ${m.objectMetrics.lengthPhys.toFixed(1)}×${m.objectMetrics.widthPhys.toFixed(1)} ${m.unit}`
                          : `#${idx + 1} ${m.lengthPhys.toFixed(1)} ${m.unit}`}
                      </span>
                      <button
                        type="button"
                        onClick={() => onDeleteMeasurement(m.id)}
                        className="text-slate-400 hover:text-rose-500 p-0.5 cursor-pointer shrink-0"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              {prompts.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10.5px] font-mono text-emerald-700 dark:text-emerald-400 font-semibold">
                    <span>{lang === 'zh' ? `SAM 提示点 (${prompts.length})` : `SAM Prompts (${prompts.length})`}</span>
                    <button type="button" onClick={onClearPrompts} className="text-slate-500 hover:text-rose-500 cursor-pointer">
                      {lang === 'zh' ? '清空' : 'Clear'}
                    </button>
                  </div>
                  {prompts.map((p, idx) => (
                    <div key={p.id} className="flex items-center justify-between gap-2 py-1 border-b border-slate-100 dark:border-slate-800/70 font-mono">
                      <span className="truncate text-slate-700 dark:text-slate-300">
                        #{idx + 1} {p.positive ? '(+)' : '(-)'} ({p.x.toFixed(0)}, {p.y.toFixed(0)})
                      </span>
                      <button
                        type="button"
                        onClick={() => onDeletePrompt(p.id)}
                        className="text-slate-400 hover:text-rose-500 p-0.5 cursor-pointer shrink-0"
                      >
                        <X className="w-3 h-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
              {strokes.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10.5px] font-mono text-blue-700 dark:text-cyan-400 font-semibold">
                    <span>{lang === 'zh' ? `分割标注 (${strokes.length})` : `Masks (${strokes.length})`}</span>
                    <button type="button" onClick={onClearStrokes} className="text-slate-500 hover:text-rose-500 cursor-pointer">
                      {lang === 'zh' ? '清空' : 'Clear'}
                    </button>
                  </div>
                  {strokes.map((st, idx) => {
                    const meta = BRUSH_CLASS_COLORS[st.classId] ?? BRUSH_CLASS_COLORS[1];
                    return (
                      <div key={st.id} className="flex items-center justify-between gap-2 py-1 border-b border-slate-100 dark:border-slate-800/70 font-mono">
                        <span className="flex items-center gap-1.5 truncate text-slate-700 dark:text-slate-300">
                          <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: meta.color }} />
                          <span>#{idx + 1} {lang === 'zh' ? meta.zh : meta.en}</span>
                        </span>
                        <button
                          type="button"
                          onClick={() => onDeleteStroke(st.id)}
                          className="text-slate-400 hover:text-rose-500 p-0.5 cursor-pointer shrink-0"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Unified Napari Layer & LUT Display Popover */}
          {showOverlayPanel && (
            <div
              ref={overlayPopoverRef}
              className="absolute right-2.5 top-10 z-30 w-68 p-3 rounded-md border border-slate-300 dark:border-slate-700 bg-white/98 dark:bg-[#0B0E17]/98 text-[11px] text-slate-800 dark:text-slate-200 space-y-2.5 shadow-xl"
            >
              <div className="flex items-center justify-between pb-1.5 border-b border-slate-200 dark:border-slate-800">
                <span className="font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5 text-blue-600 dark:text-cyan-400" />
                  <span>{lang === 'zh' ? '图层与图像显示' : 'Layers & Display'}</span>
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setContrast(1);
                    setBrightness(0);
                    setOverlayOpacity(0.9);
                  }}
                  className="px-1.5 py-0.5 rounded border border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:border-blue-500 dark:hover:border-cyan-400 flex items-center gap-1 text-[10.5px] cursor-pointer"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>{lang === 'zh' ? '重置' : 'Reset'}</span>
                </button>
              </div>

              {/* Layer Visibility & Rendering Switches */}
              <div className="space-y-1.5">
                <label className="flex items-center justify-between py-0.5 cursor-pointer">
                  <span>{lang === 'zh' ? '分割边框' : 'Contours'}</span>
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                    className="accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="flex items-center justify-between py-0.5 cursor-pointer">
                  <span className="flex items-center gap-1">
                    <Type className="w-3 h-3 text-slate-400" />
                    <span>{lang === 'zh' ? '目标编号文字' : 'Object Labels'}</span>
                  </span>
                  <input
                    type="checkbox"
                    checked={showOverlayLabels}
                    onChange={(e) => setShowOverlayLabels(e.target.checked)}
                    className="accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="flex items-center justify-between py-0.5 cursor-pointer">
                  <span>{lang === 'zh' ? '半透明掩膜填充' : 'Mask Fill'}</span>
                  <input
                    type="checkbox"
                    checked={showOverlayFill}
                    onChange={(e) => setShowOverlayFill(e.target.checked)}
                    className="accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                {visibleLowConfSegments.length > 0 && !isRawSource && !isCropPreview && (
                  <label className="flex items-center justify-between py-0.5 cursor-pointer">
                    <span>
                      {lang === 'zh'
                        ? `低置信框标 (${visibleLowConfSegments.length})`
                        : `Low-Conf Boxes (${visibleLowConfSegments.length})`}
                    </span>
                    <input
                      type="checkbox"
                      checked={showLowConfHighlight}
                      onChange={onToggleLowConfHighlight}
                      className="accent-rose-500 cursor-pointer"
                    />
                  </label>
                )}
              </div>

              {/* Contour Style */}
              <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-1.5">
                <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                  {lang === 'zh' ? '轮廓模式' : 'Contour Style'}
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {(['exact', 'smooth'] as const).map((style) => (
                    <button
                      key={style}
                      type="button"
                      onClick={() => setContourStyle(style)}
                      className={`h-6 rounded border text-[10.5px] cursor-pointer transition-colors ${
                        contourStyle === style
                          ? 'border-blue-600 dark:border-cyan-400 bg-blue-50 dark:bg-cyan-500/20 text-blue-700 dark:text-cyan-200 font-semibold'
                          : 'border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {style === 'exact'
                        ? lang === 'zh'
                          ? '严格像素边界'
                          : 'Exact Pixel'
                        : lang === 'zh'
                        ? '轻微平滑'
                        : 'Light Smooth'}
                    </button>
                  ))}
                </div>
              </div>

              {/* Occluded Particles Display (Single Source of Truth!) */}
              <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-1.5">
                <div className="flex items-center justify-between text-[10.5px] text-slate-500 dark:text-slate-400">
                  <span>{lang === 'zh' ? '被遮挡颗粒显示' : 'Occluded Particles'}</span>
                  {occludedCount > 0 && (
                    <span className="font-mono text-purple-600 dark:text-purple-300">
                      {occludedCount}
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-1">
                  {(
                    [
                      { id: 'highlight' as OccludedDisplayMode, zh: '异色', en: 'Distinct' },
                      { id: 'normal' as OccludedDisplayMode, zh: '同色', en: 'Same' },
                      { id: 'hide' as OccludedDisplayMode, zh: '隐藏', en: 'Hide' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => onChangeOccludedDisplayMode(opt.id)}
                      className={`h-6 rounded border text-[10.5px] cursor-pointer transition-colors ${
                        occludedDisplayMode === opt.id
                          ? 'border-purple-500 bg-purple-50 dark:bg-purple-500/20 text-purple-700 dark:text-purple-200 font-semibold'
                          : 'border-slate-300 dark:border-slate-700 text-slate-600 dark:text-slate-400'
                      }`}
                    >
                      {lang === 'zh' ? opt.zh : opt.en}
                    </button>
                  ))}
                </div>
              </div>

              {/* Single Overlay Opacity + Image LUT Contrast/Brightness */}
              <div className="pt-2 border-t border-slate-200 dark:border-slate-800 space-y-2">
                <label className="block space-y-0.5">
                  <div className="flex justify-between font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                    <span>{lang === 'zh' ? '掩膜填充透明度' : 'Mask Fill Opacity'}</span>
                    <span>{Math.round(maskFillOpacity * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.95}
                    step={0.05}
                    value={maskFillOpacity}
                    onChange={(e) => setMaskFillOpacity(Number(e.target.value))}
                    className="w-full accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="block space-y-0.5">
                  <div className="flex justify-between font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                    <span>{t('canvas_opacity', lang)}</span>
                    <span>{Math.round(overlayOpacity * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={overlayOpacity}
                    onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                    className="w-full accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="block space-y-0.5">
                  <div className="flex justify-between font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                    <span>{lang === 'zh' ? '对比度 (LUT)' : 'Contrast (LUT)'}</span>
                    <span>{contrast.toFixed(2)}×</span>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.4}
                    step={0.05}
                    value={contrast}
                    onChange={(e) => setContrast(Number(e.target.value))}
                    className="w-full accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
                <label className="block space-y-0.5">
                  <div className="flex justify-between font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                    <span>{lang === 'zh' ? '亮度偏移' : 'Brightness'}</span>
                    <span>{brightness > 0 ? `+${brightness}` : brightness}</span>
                  </div>
                  <input
                    type="range"
                    min={-80}
                    max={80}
                    step={2}
                    value={brightness}
                    onChange={(e) => setBrightness(Number(e.target.value))}
                    className="w-full accent-blue-600 dark:accent-cyan-400 cursor-pointer"
                  />
                </label>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Stage Body: Docked QuPath Left Tool Rail + Clean Canvas Viewport */}
      <div className="relative flex-1 min-h-0 flex overflow-hidden">
        {effectiveCompareStagesOn && result && result.stepPreviews.length > 0 ? (
          <WorkflowStageCompareView
            specimen={specimen}
            result={result}
            lang={lang}
            darkMode={darkMode}
            contrast={contrast}
            brightness={brightness}
            leftStageId={effectiveLeftStageId}
            rightStageId={effectiveRightStageId}
            onChangeLeftStageId={setLeftStageId}
            onChangeRightStageId={setRightStageId}
            onClose={toggleCompareStages}
          />
        ) : (
          <>
            {/* QuPath-style Docked Left Tool Rail (zero overlap over specimen pixels) */}
            <aside
              aria-label={lang === 'zh' ? '画布工具栏' : 'Canvas tools'}
              className="w-10 shrink-0 border-r border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0B0E17] py-2 flex flex-col items-center gap-1 overflow-y-auto z-10"
            >
              {toolGroups.map((group, gIdx) => (
                <div key={gIdx} className="flex flex-col items-center gap-1 w-full px-1">
                  {gIdx > 0 && (
                    <span
                      className="w-5 h-px bg-slate-200 dark:bg-slate-800 my-0.5"
                      aria-hidden="true"
                    />
                  )}
                  {group.map((tool) => {
                    const Icon = tool.icon;
                    const active = toolMode === tool.id;
                    return (
                      <button
                        key={tool.id}
                        type="button"
                        title={t(tool.labelKey, lang)}
                        aria-label={t(tool.labelKey, lang)}
                        onClick={() => onChangeToolMode(tool.id)}
                        className={`w-7.5 h-7.5 rounded flex items-center justify-center border transition-colors cursor-pointer ${
                          active
                            ? 'border-blue-600 dark:border-cyan-400 bg-blue-600 dark:bg-cyan-500 text-white dark:text-slate-950 shadow-2xs'
                            : 'border-transparent text-slate-600 dark:text-slate-300 hover:border-slate-300 dark:hover:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-950 dark:hover:text-white'
                        }`}
                      >
                        <Icon className="w-3.5 h-3.5" />
                      </button>
                    );
                  })}
                </div>
              ))}
            </aside>

            {/* Main High-DPI Canvas Viewport */}
            <div
              ref={containerRef}
              className={`relative flex-1 min-h-0 w-full ${cursorClass}`}
              onWheel={handleWheel}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onContextMenu={handleContextMenu}
              onMouseLeave={() => {
                setCursorInfo(null);
                setHoverSegPreview(null);
                setHoverCalSnap(null);
                lastHoverImgPtRef.current = null;
                middleSensDragRef.current = null;
                setHoveredRefineProposal(null);
                if (isDragging && toolMode === 'pan') {
                  setIsDragging(false);
                  dragStartRef.current = null;
                }
              }}
            >
              <canvas ref={canvasRef} className="block w-full h-full" />

              {/* Compact Classification Color Legend (only when Classification & QC is enabled) */}
              {classificationEnabled &&
                showOverlay &&
                !peekOriginal &&
                result &&
                !isRawSource &&
                !isCropPreview &&
                classLegend.length > 0 && (
                  <div className="pointer-events-none absolute top-2.5 left-2.5 z-20 flex flex-wrap items-center gap-x-2.5 gap-y-1 px-2.5 py-1.5 rounded border border-slate-300/90 dark:border-slate-700/90 bg-white/92 dark:bg-[#0B0E17]/90 text-[10.5px] font-mono text-slate-800 dark:text-slate-100 shadow-sm max-w-[75%]">
                    <span className="text-[10px] font-sans font-semibold text-slate-500 dark:text-slate-400">
                      {lang === 'zh' ? '分类图例' : 'Classes'}
                    </span>
                    {classLegend.map((item) => (
                      <span key={item.key} className="inline-flex items-center gap-1 whitespace-nowrap">
                        <span
                          className="w-2.5 h-2.5 rounded-[2px] border border-white/50 shrink-0"
                          style={{ backgroundColor: item.color }}
                        />
                        <span className="font-sans">{lang === 'zh' ? item.labelZh : item.labelEn}</span>
                        <span className="text-slate-500 dark:text-slate-400 tabular-nums">
                          {item.count}
                        </span>
                      </span>
                    ))}
                  </div>
                )}

              {/* Transient HUD Feedback Toast (centered top) */}
              {(hudMessage || peekOriginal) && (
                <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20 px-3 py-1 rounded border border-slate-700/80 bg-slate-950/88 text-slate-100 font-mono text-[11.5px] font-semibold shadow-lg tabular-nums">
                  {peekOriginal
                    ? lang === 'zh'
                      ? '透视纯原图（松开 \\ 恢复）'
                      : 'Peeking Original (Release \\)'
                    : hudMessage}
                </div>
              )}

              {/* Inline Manual Correction Bar when a low-confidence box is clicked */}
              {activeCorrectionSeg && !isRawSource && !isCropPreview && (
                <div
                  ref={correctionBarRef}
                  className="absolute left-1/2 -translate-x-1/2 bottom-3 z-30 max-w-[92%] flex flex-wrap items-center gap-2 px-3 py-1.5 rounded-md border border-rose-400 dark:border-rose-500/60 bg-white/97 dark:bg-[#0D0B14]/96 text-[11px] text-slate-900 dark:text-slate-100 shadow-lg"
                >
                  <div className="flex items-center gap-1.5 font-mono text-rose-700 dark:text-rose-300 pr-2 border-r border-slate-200 dark:border-slate-800">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    <span className="font-semibold">
                      {lang === 'zh' ? activeCorrectionSeg.labelZh : activeCorrectionSeg.labelEn}
                    </span>
                    <span className="text-[10px] opacity-80 tabular-nums">
                      ΔI={activeCorrectionSeg.localContrast}
                    </span>
                  </div>
                  <div className="flex items-center flex-wrap gap-1.5">
                    {activeCorrectionSeg.objectId !== undefined && (() => {
                      const targetObj = result?.objects.find((o) => o.id === activeCorrectionSeg.objectId);
                      const isExcl = Boolean(targetObj?.excluded);
                      return (
                        <button
                          type="button"
                          onClick={() => {
                            onAddCorrection({
                              specimenId: specimen.id,
                              objectId: activeCorrectionSeg.objectId!,
                              field: 'excluded',
                              oldValue: isExcl,
                              newValue: !isExcl,
                            });
                            onTriggerLowConfCorrection(null);
                          }}
                          className="h-6 px-2 rounded bg-rose-50 dark:bg-rose-500/20 border border-rose-400 dark:border-rose-500/50 text-rose-700 dark:text-rose-200 font-semibold cursor-pointer"
                        >
                          {isExcl ? (lang === 'zh' ? '恢复' : 'Restore') : lang === 'zh' ? '排除误检' : 'Exclude'}
                        </button>
                      );
                    })()}
                    <button
                      type="button"
                      onClick={() => {
                        const pad = 16;
                        const maxY = specimen.calibration.cropRows ?? specimen.height;
                        const rx = Math.max(0, activeCorrectionSeg.bbox.x - pad);
                        const ry = Math.max(0, activeCorrectionSeg.bbox.y - pad);
                        const rw = Math.min(specimen.width - rx, activeCorrectionSeg.bbox.width + pad * 2);
                        const rh = Math.min(maxY - ry, activeCorrectionSeg.bbox.height + pad * 2);
                        if (rw >= 20 && rh >= 20) onChangeRoi({ x: rx, y: ry, width: rw, height: rh });
                        onTriggerLowConfCorrection(null);
                      }}
                      className="h-6 px-2 rounded bg-blue-50 dark:bg-cyan-500/15 border border-blue-400 dark:border-cyan-500/45 text-blue-700 dark:text-cyan-200 font-semibold cursor-pointer"
                    >
                      {lang === 'zh' ? '局部 ROI 重算' : 'Focus ROI'}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDismissLowConfSegment(activeCorrectionSeg.id)}
                      className="h-6 px-2 rounded border border-emerald-500/60 bg-emerald-50 dark:bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 font-semibold flex items-center gap-1 cursor-pointer"
                    >
                      <Check className="w-3 h-3" />
                      <span>{lang === 'zh' ? '确认无误' : 'OK'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onTriggerLowConfCorrection(null)}
                      className="h-6 w-6 rounded border border-slate-300 dark:border-slate-700 text-slate-500 flex items-center justify-center cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Napari-Style Bottom Telemetry Strip (Live KPIs + Cursor Coordinates & Intensity — Zero Repeated Filename) */}
      <div className="h-6.5 shrink-0 border-t border-slate-200 dark:border-slate-800 bg-white dark:bg-[#0B0E17] px-3 flex items-center justify-between gap-3 text-[11px] font-mono tabular-nums text-slate-600 dark:text-slate-400">
        <div className="flex items-center gap-2.5 min-w-0 truncate">
          {importInspecting ? (
            <span className="flex items-center gap-1 text-blue-600 dark:text-cyan-400">
              <Loader2 className="w-3 h-3 animate-spin" />
              <span>{lang === 'zh' ? '识别中…' : 'Scanning…'}</span>
            </span>
          ) : result ? (
            <>
              <span className="text-slate-900 dark:text-slate-200 font-medium">
                {result.summary[0]
                  ? `${lang === 'zh' ? result.summary[0].labelZh : result.summary[0].labelEn}: ${String(result.summary[0].value ?? '—')}${result.summary[0].unit ? ` ${result.summary[0].unit}` : ''}`
                  : lang === 'zh'
                  ? '分析完成'
                  : 'Done'}
              </span>
              {result.summary[1] && (
                <>
                  <span className="text-slate-300 dark:text-slate-700">·</span>
                  <span className="hidden sm:inline">
                    {lang === 'zh' ? result.summary[1].labelZh : result.summary[1].labelEn}:{' '}
                    <strong className="text-slate-800 dark:text-slate-200">
                      {String(result.summary[1].value ?? '—')}
                    </strong>
                    {result.summary[1].unit ? ` ${result.summary[1].unit}` : ''}
                  </span>
                </>
              )}
              <span className="text-slate-300 dark:text-slate-700">·</span>
              <span className="text-slate-500">{result.durationMs.toFixed(0)} ms</span>
            </>
          ) : (
            <span className="text-amber-600 dark:text-amber-400">
              {lang === 'zh' ? '待执行分割' : 'Ready to segment'}
            </span>
          )}
          {importRep?.scaleBarCropped && (
            <span className="text-slate-400 hidden lg:inline">
              · {lang === 'zh' ? `已裁 ${importRep.croppedBarPx}px` : `Crop ${importRep.croppedBarPx}px`}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          {cursorInfo ? (
            <span className="flex items-center gap-1.5 text-slate-900 dark:text-slate-200">
              <Crosshair className="w-3 h-3 text-blue-600 dark:text-cyan-400" />
              <span>
                [{Math.round(cursorInfo.x)}, {Math.round(cursorInfo.y)}] px
              </span>
              <span className="text-slate-300 dark:text-slate-700">·</span>
              <span>
                ({(cursorInfo.x * specimen.calibration.pixelSize).toFixed(1)},{' '}
                {(cursorInfo.y * specimen.calibration.pixelSize).toFixed(1)}) {specimen.calibration.spaceUnit}
              </span>
              <span className="text-slate-300 dark:text-slate-700">·</span>
              <span>I={cursorInfo.intensity.toFixed(0)}</span>
            </span>
          ) : (
            <span className="text-slate-500">
              {viewWidth}×{viewHeight} px · {specimen.calibration.pixelSize} {specimen.calibration.spaceUnit}/px
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
