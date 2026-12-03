import type {
  AnnotationStroke,
  OverlayShape,
  PromptPoint,
  RoiRect,
  Specimen,
  TrainingRoiBox,
} from '../types/vexel';
import { runPromptSegmentation, type SmartSegmentResult } from './mlRuntime';

/**
 * Closed-Loop Brush Auto-Fill:
 * Detects when a freehand brush stroke forms a closed boundary loop around a particle
 * (start & end points close together, or self-intersecting ring with meaningful area)
 * and automatically converts it into a filled polygon mask (`source: 'brush_loop'`).
 */
export function tryConvertStrokeToClosedPolygon(
  stroke: AnnotationStroke,
  enabled = true
): AnnotationStroke {
  if (!enabled || stroke.polygon || stroke.points.length < 6) {
    return stroke;
  }
  const pts = stroke.points;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let arcLen = 0;

  for (let i = 0; i < pts.length; i++) {
    const [x, y] = pts[i];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (i > 0) {
      arcLen += Math.hypot(x - pts[i - 1][0], y - pts[i - 1][1]);
    }
  }

  const diag = Math.hypot(maxX - minX, maxY - minY);
  if (diag < 8 || arcLen < 20) return stroke;

  const first = pts[0];
  const last = pts[pts.length - 1];
  const endDist = Math.hypot(last[0] - first[0], last[1] - first[1]);
  const closeThreshold = Math.max(20, stroke.radius * 2.6, diag * 0.28);

  // Extract closed loop points: either start->end close enough, or find earliest-to-latest near-intersection
  let loopPts: Array<[number, number]> | null = null;
  if (endDist <= closeThreshold) {
    loopPts = pts;
  } else {
    // Check if user slightly overshot start point (tail approaches an earlier point forming a loop)
    const selfTol = Math.max(12, stroke.radius * 1.6);
    const minLoopSpan = Math.max(5, Math.floor(pts.length * 0.35));
    outer: for (let i = 0; i < pts.length - minLoopSpan; i++) {
      for (let j = pts.length - 1; j >= i + minLoopSpan; j--) {
        if (Math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]) <= selfTol) {
          loopPts = pts.slice(i, j + 1);
          break outer;
        }
      }
    }
  }

  if (!loopPts || loopPts.length < 5) return stroke;

  // Shoelace enclosed polygon area
  let area2 = 0;
  for (let i = 0; i < loopPts.length; i++) {
    const [x1, y1] = loopPts[i];
    const [x2, y2] = loopPts[(i + 1) % loopPts.length];
    area2 += x1 * y2 - x2 * y1;
  }
  const areaPx = Math.abs(area2) * 0.5;

  // Reject degenerate thin back-and-forth lines (must enclose meaningful 2D area)
  if (areaPx < 36 || areaPx < diag * diag * 0.08) {
    return stroke;
  }

  return {
    ...stroke,
    polygon: loopPts.map(([x, y]) => [x, y] as [number, number]),
    areaPx: Math.round(areaPx),
    source: 'brush_loop',
  };
}

export interface RoiTrainingCoverage {
  roiId: string;
  label: string;
  rect: RoiRect;
  areaPx: number;
  foregroundPixels: number;
  boundaryPixels: number;
  backgroundPixels: number;
  particleCount: number;
  ready: boolean;
}

export interface MultiRoiTrainingBundle {
  strokes: AnnotationStroke[];
  roiCoverages: RoiTrainingCoverage[];
  totalForegroundPixels: number;
  totalBoundaryPixels: number;
  totalBackgroundPixels: number;
  totalParticles: number;
  readyRoiCount: number;
  promptSegments: SmartSegmentResult[];
  /** Tight bounding box around all ready ROIs (+ halo) for 5x-20x faster cropped feature extraction */
  trainingCropRoi: RoiRect | null;
  /** True when 3-class (Core / Boundary-Crevice / Background) supervision was synthesized */
  boundaryAware: boolean;
}

function clampRect(rect: RoiRect, width: number, maxY: number): RoiRect {
  const x = Math.max(0, Math.min(width - 1, Math.round(rect.x)));
  const y = Math.max(0, Math.min(maxY - 1, Math.round(rect.y)));
  const w = Math.max(1, Math.min(width - x, Math.round(rect.width)));
  const h = Math.max(1, Math.min(maxY - y, Math.round(rect.height)));
  return { x, y, width: w, height: h };
}

/**
 * Compute a tight union bounding box (+ halo) around all ready Training ROIs
 * so multi-scale 24ch feature extraction runs only on the cropped ROI region
 * instead of wasting 90% compute/RAM on full 2K/4K images.
 */
export function computeTrainingRoisBoundingBox(
  rois: RoiRect[],
  width: number,
  maxY: number,
  halo = 24
): RoiRect | null {
  if (rois.length === 0) return null;
  let minX = width;
  let minY = maxY;
  let maxX = 0;
  let maxYBox = 0;
  for (const r of rois) {
    if (r.x < minX) minX = r.x;
    if (r.y < minY) minY = r.y;
    if (r.x + r.width > maxX) maxX = r.x + r.width;
    if (r.y + r.height > maxYBox) maxYBox = r.y + r.height;
  }
  const x0 = Math.max(0, Math.floor(minX - halo));
  const y0 = Math.max(0, Math.floor(minY - halo));
  const x1 = Math.min(width, Math.ceil(maxX + halo));
  const y1 = Math.min(maxY, Math.ceil(maxYBox + halo));
  if (x1 - x0 < 16 || y1 - y0 < 16) return null;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** Convert an OverlayShape (polygon / circle / box) into a closed polygon ring. */
function shapeToPolygon(shape: OverlayShape): Array<[number, number]> | null {
  if (shape.kind === 'polygon' && shape.points.length >= 3) {
    return shape.points;
  }
  if (shape.kind === 'circle' && shape.points.length >= 2) {
    const [cx, cy] = shape.points[0];
    const rx = Math.max(1.5, Math.abs(shape.points[1][0]));
    const ry = Math.max(1.5, Math.abs(shape.points[1][1] ?? rx));
    const n = 28;
    const pts: Array<[number, number]> = [];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      pts.push([cx + Math.cos(a) * rx, cy + Math.sin(a) * ry]);
    }
    return pts;
  }
  if (shape.kind === 'box' && shape.points.length >= 2) {
    const [x0, y0] = shape.points[0];
    const [x1, y1] = shape.points[1];
    return [
      [x0, y0],
      [x1, y0],
      [x1, y1],
      [x0, y1],
    ];
  }
  return null;
}

/**
 * Human-in-the-Loop Delta Editing:
 * When the user draws a Training ROI during "Manual Refine", automatically import
 * existing segmentation contours inside that ROI as editable AnnotationStrokes so
 * users only delete false positives & add/fix missed boundaries instead of starting from scratch!
 */
export function importExistingShapesIntoRoiStrokes(
  roiBox: TrainingRoiBox,
  shapes: OverlayShape[],
  existingStrokes: AnnotationStroke[]
): AnnotationStroke[] {
  const { x: rx, y: ry, width: rw, height: rh } = roiBox.rect;
  const rx1 = rx + rw;
  const ry1 = ry + rh;

  const alreadyImportedObjIds = new Set<number>();
  for (const st of existingStrokes) {
    if (st.sourceObjectId !== undefined) alreadyImportedObjIds.add(st.sourceObjectId);
  }

  const imported: AnnotationStroke[] = [];
  for (const shape of shapes) {
    if (shape.layer !== 'segmentation') continue;
    if (shape.objectId !== undefined && alreadyImportedObjIds.has(shape.objectId)) continue;

    const poly = shapeToPolygon(shape);
    if (!poly || poly.length < 3) continue;

    // Check centroid or any vertex inside the ROI
    let cx = 0;
    let cy = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [px, py] of poly) {
      cx += px;
      cy += py;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }
    cx /= poly.length;
    cy /= poly.length;

    const intersects = maxX >= rx && minX <= rx1 && maxY >= ry && minY <= ry1;
    if (!intersects) continue;

    // Shoelace area estimate
    let area2 = 0;
    for (let i = 0; i < poly.length; i++) {
      const [x1, y1] = poly[i];
      const [x2, y2] = poly[(i + 1) % poly.length];
      area2 += x1 * y2 - x2 * y1;
    }
    const areaPx = Math.max(1, Math.round(Math.abs(area2) * 0.5));

    imported.push({
      id: `imp_${roiBox.id}_${shape.objectId ?? shape.id}_${imported.length}`,
      classId: 1,
      radius: 2,
      points: [[cx, cy]],
      polygon: poly,
      holes: shape.holes,
      areaPx,
      source: 'imported_seg',
      sourceObjectId: shape.objectId,
      roiId: roiBox.id,
    });
    if (shape.objectId !== undefined) alreadyImportedObjIds.add(shape.objectId);
  }

  return imported;
}

function rasterizePolygonIntoLocalMask(
  outer: Array<[number, number]>,
  holes: Array<Array<[number, number]>> | undefined,
  rx: number,
  ry: number,
  rw: number,
  rh: number,
  outMask: Uint8Array,
  value: number,
  instanceIdMask?: Int32Array,
  instanceId?: number
): boolean {
  const rings: Array<Array<[number, number]>> = [outer];
  if (holes) {
    for (const h of holes) {
      if (h.length >= 3) rings.push(h);
    }
  }
  let minY = Infinity;
  let maxY = -Infinity;
  for (const ring of rings) {
    for (const [, py] of ring) {
      const ly = py - ry;
      if (ly < minY) minY = ly;
      if (ly > maxY) maxY = ly;
    }
  }
  const y0 = Math.max(0, Math.floor(minY));
  const y1 = Math.min(rh - 1, Math.ceil(maxY));
  if (y0 > y1) return false;

  let hit = false;
  const xs: number[] = [];
  for (let y = y0; y <= y1; y++) {
    const scanY = y + 0.5;
    xs.length = 0;
    for (const ring of rings) {
      const len = ring.length;
      for (let i = 0, j = len - 1; i < len; j = i++) {
        const x1 = ring[i][0] - rx;
        const y1p = ring[i][1] - ry;
        const x2 = ring[j][0] - rx;
        const y2p = ring[j][1] - ry;
        if ((y1p <= scanY && y2p > scanY) || (y2p <= scanY && y1p > scanY)) {
          xs.push(x1 + ((scanY - y1p) / (y2p - y1p)) * (x2 - x1));
        }
      }
    }
    if (xs.length < 2) continue;
    xs.sort((a, b) => a - b);
    const rowOff = y * rw;
    for (let k = 0; k + 1 < xs.length; k += 2) {
      const xStart = Math.max(0, Math.ceil(xs[k] - 0.5));
      const xEnd = Math.min(rw - 1, Math.floor(xs[k + 1] - 0.5));
      for (let x = xStart; x <= xEnd; x++) {
        outMask[rowOff + x] = value;
        if (instanceIdMask && instanceId !== undefined) {
          instanceIdMask[rowOff + x] = instanceId;
        }
        hit = true;
      }
    }
  }
  return hit;
}

function rasterizeBrushIntoLocalMask(
  stroke: AnnotationStroke,
  rx: number,
  ry: number,
  rw: number,
  rh: number,
  outMask: Uint8Array,
  value: number,
  instanceIdMask?: Int32Array,
  instanceId?: number
): boolean {
  const r = Math.max(1, Math.round(stroke.radius));
  const r2 = r * r;
  let hit = false;
  for (const [px, py] of stroke.points) {
    const cx = Math.round(px) - rx;
    const cy = Math.round(py) - ry;
    if (cx + r < 0 || cx - r >= rw || cy + r < 0 || cy - r >= rh) continue;
    const y0 = Math.max(0, cy - r);
    const y1 = Math.min(rh - 1, cy + r);
    const x0 = Math.max(0, cx - r);
    const x1 = Math.min(rw - 1, cx + r);
    for (let y = y0; y <= y1; y++) {
      const dy = y - cy;
      const dy2 = dy * dy;
      const rowOff = y * rw;
      for (let x = x0; x <= x1; x++) {
        const dx = x - cx;
        if (dx * dx + dy2 <= r2) {
          outMask[rowOff + x] = value;
          if (instanceIdMask && instanceId !== undefined) {
            instanceIdMask[rowOff + x] = instanceId;
          }
          hit = true;
        }
      }
    }
  }
  return hit;
}

/**
 * Synthesize high-accuracy Multi-ROI Training Labels from SAM polygons, closed-loop brush fills,
 * freehand strokes, and imported/refined existing segmentation contours:
 *  - Class 1: Particle Interior / Core (foreground)
 *  - Class 3 (when boundaryAware=true and sufficient boundary pixels exist): 1px Particle Boundary & Touching Crevice
 *  - Class 2: Verified Background (unannotated pixels inside each completed ROI outside a 2px guard band)
 * Also computes `trainingCropRoi` so deep feature extraction runs strictly on the ROI crop (+24px halo).
 */
export function buildMultiRoiTrainingBundle(
  specimen: Specimen,
  trainingRois: TrainingRoiBox[],
  strokes: AnnotationStroke[],
  prompts: PromptPoint[],
  workingGray?: Float32Array,
  options: { boundaryAware?: boolean } = {}
): MultiRoiTrainingBundle {
  const boundaryAwareReq = options.boundaryAware ?? true;
  const fullW = specimen.width;
  const maxY = specimen.calibration.cropRows ?? specimen.height;
  const gray =
    workingGray && workingGray.length === fullW * specimen.height ? workingGray : specimen.gray;

  // Resolve any active SAM positive/negative prompts into polygon contours
  const promptSegments = prompts.some((p) => p.positive)
    ? runPromptSegmentation(
        gray,
        fullW,
        specimen.height,
        prompts,
        maxY,
        null,
        specimen.calibration.pixelSize,
        specimen.calibration.spaceUnit
      )
    : [];

  // Convert prompt contours into synthetic SAM polygon strokes (class 1 = foreground)
  const promptStrokes: AnnotationStroke[] = promptSegments.map((seg, idx) => ({
    id: `sam_prompt_poly_${idx}`,
    classId: 1,
    radius: 1,
    points: [[seg.cx, seg.cy]],
    polygon: seg.points,
    holes: seg.holes,
    areaPx: seg.areaPx,
    source: 'sam_click',
  }));

  const combinedInputStrokes = [...strokes, ...promptStrokes];
  const synthesizedStrokes: AnnotationStroke[] = [];
  const roiCoverages: RoiTrainingCoverage[] = [];
  const readyRects: RoiRect[] = [];

  let totalForegroundPixels = 0;
  let totalBoundaryPixels = 0;
  let totalBackgroundPixels = 0;
  let totalParticles = 0;
  let readyRoiCount = 0;

  for (const roiBox of trainingRois) {
    const rect = clampRect(roiBox.rect, fullW, maxY);
    const { x: rx, y: ry, width: rw, height: rh } = rect;
    const localMask = new Uint8Array(rw * rh); // 0=unlabeled, 1=foreground, 2=explicit bg
    const instanceMask = new Int32Array(rw * rh); // distinct instance IDs for crevice detection
    let roiParticles = 0;
    let nextInstId = 1;

    for (const st of combinedInputStrokes) {
      const val = st.classId === 2 ? 2 : 1;
      const instId = val === 1 ? nextInstId++ : 0;
      let hit = false;
      if (st.polygon && st.polygon.length >= 3) {
        hit = rasterizePolygonIntoLocalMask(
          st.polygon,
          st.holes,
          rx,
          ry,
          rw,
          rh,
          localMask,
          val,
          instanceMask,
          instId
        );
      } else if (st.points.length > 0) {
        hit = rasterizeBrushIntoLocalMask(
          st,
          rx,
          ry,
          rw,
          rh,
          localMask,
          val,
          instanceMask,
          instId
        );
      }
      if (hit && val === 1) {
        roiParticles += 1;
      }
    }

    let rawFgCount = 0;
    for (let i = 0; i < localMask.length; i++) {
      if (localMask[i] === 1) rawFgCount++;
    }

    // Detect 1px particle boundaries & touching-particle crevices for 3-class boundary-aware training
    const boundaryMask = new Uint8Array(rw * rh);
    let boundaryCount = 0;
    if (boundaryAwareReq && rawFgCount >= 40) {
      for (let y = 1; y < rh - 1; y++) {
        const row = y * rw;
        for (let x = 1; x < rw - 1; x++) {
          const i = row + x;
          if (localMask[i] !== 1) continue;
          const myInst = instanceMask[i];
          const nL = localMask[i - 1];
          const nR = localMask[i + 1];
          const nU = localMask[i - rw];
          const nD = localMask[i + rw];
          const touchesBg = nL !== 1 || nR !== 1 || nU !== 1 || nD !== 1;
          const touchesOtherParticle =
            (nL === 1 && instanceMask[i - 1] !== myInst) ||
            (nR === 1 && instanceMask[i + 1] !== myInst) ||
            (nU === 1 && instanceMask[i - rw] !== myInst) ||
            (nD === 1 && instanceMask[i + rw] !== myInst);
          if (touchesBg || touchesOtherParticle) {
            boundaryMask[i] = 1;
            boundaryCount++;
          }
        }
      }
      // Only keep boundary class when a healthy core remains (>= 40% of fg is core)
      if (boundaryCount < 16 || rawFgCount - boundaryCount < Math.max(24, rawFgCount * 0.4)) {
        boundaryMask.fill(0);
        boundaryCount = 0;
      }
    }

    // Build 2px guard band outside foreground so uncertain boundary pixels are not forced to background
    const guard = new Uint8Array(rw * rh);
    if (rawFgCount > 0) {
      for (let y = 0; y < rh; y++) {
        for (let x = 0; x < rw; x++) {
          if (localMask[y * rw + x] !== 1) continue;
          const y0 = Math.max(0, y - 2);
          const y1 = Math.min(rh - 1, y + 2);
          const x0 = Math.max(0, x - 2);
          const x1 = Math.min(rw - 1, x + 2);
          for (let yy = y0; yy <= y1; yy++) {
            const off = yy * rw;
            for (let xx = x0; xx <= x1; xx++) {
              guard[off + xx] = 1;
            }
          }
        }
      }
    }

    const fgPoints: Array<[number, number]> = [];
    const boundPoints: Array<[number, number]> = [];
    const bgPoints: Array<[number, number]> = [];
    let fgCount = 0;
    let bgCount = 0;

    // Dense coverage across ROI (keep boundary points at stride=1 for razor-sharp edges!)
    const area = rw * rh;
    const stride = area > 64000 ? 3 : area > 20000 ? 2 : 1;

    if (rawFgCount > 0) {
      for (let y = 0; y < rh; y++) {
        const rowOff = y * rw;
        const onStrideY = y % stride === 0;
        for (let x = 0; x < rw; x++) {
          const idx = rowOff + x;
          if (boundaryMask[idx] === 1) {
            boundPoints.push([rx + x, ry + y]);
            continue;
          }
          if (!onStrideY || x % stride !== 0) continue;
          if (localMask[idx] === 1) {
            fgPoints.push([rx + x, ry + y]);
            fgCount++;
          } else if (localMask[idx] === 2 || guard[idx] === 0) {
            bgPoints.push([rx + x, ry + y]);
            bgCount++;
          }
        }
      }
    }

    const ready = fgCount >= 8 && bgCount >= 8;
    if (ready) {
      readyRoiCount++;
      readyRects.push(rect);
      synthesizedStrokes.push({
        id: `roi_fg_${roiBox.id}`,
        classId: 1,
        radius: Math.max(1, Math.ceil(stride * 0.7)),
        points: fgPoints,
        source: 'brush',
      });
      synthesizedStrokes.push({
        id: `roi_bg_${roiBox.id}`,
        classId: 2,
        radius: Math.max(1, Math.ceil(stride * 0.7)),
        points: bgPoints,
        source: 'brush',
      });
      if (boundPoints.length >= 16) {
        synthesizedStrokes.push({
          id: `roi_bnd_${roiBox.id}`,
          classId: 3,
          radius: 1,
          points: boundPoints,
          source: 'brush',
        });
      }
    }

    totalForegroundPixels += rawFgCount;
    totalBoundaryPixels += boundPoints.length;
    totalBackgroundPixels += bgCount;
    totalParticles += roiParticles;

    roiCoverages.push({
      roiId: roiBox.id,
      label: roiBox.label,
      rect,
      areaPx: area,
      foregroundPixels: rawFgCount,
      boundaryPixels: boundPoints.length,
      backgroundPixels: bgCount,
      particleCount: roiParticles,
      ready,
    });
  }

  return {
    strokes: synthesizedStrokes,
    roiCoverages,
    totalForegroundPixels,
    totalBoundaryPixels,
    totalBackgroundPixels,
    totalParticles,
    readyRoiCount,
    promptSegments,
    trainingCropRoi: computeTrainingRoisBoundingBox(readyRects, fullW, maxY, 24),
    boundaryAware: totalBoundaryPixels >= 16,
  };
}
