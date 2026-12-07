import type { DetectionObject, Lang, OverlayShape } from '../types/vexel';

/**
 * 12 perceptually distinct, vivid qualitative colors curated for microscopy
 * instance segmentation overlays over both dark (SEM/fluorescence) and bright
 * (brightfield/optical) backgrounds.
 */
export const INSTANCE_PALETTE: readonly string[] = [
  '#06B6D4', // Cyan
  '#F59E0B', // Amber
  '#F43F5E', // Rose
  '#10B981', // Emerald
  '#A855F7', // Purple
  '#F97316', // Orange
  '#3B82F6', // Blue
  '#84CC16', // Lime
  '#EC4899', // Pink
  '#14B8A6', // Teal
  '#EAB308', // Yellow
  '#6366F1', // Indigo
] as const;

/**
 * Default alpha for semi-transparent segmentation mask fill (60% opacity).
 * High enough to make adjacent particles unmistakably distinct in dense fields
 * while still allowing underlying micrograph texture to show through cleanly.
 */
export const MASK_FILL_ALPHA = 0.6;

/**
 * Convert a CSS hex / rgb / hsl color into an RGBA/HSLA string with explicit alpha.
 */
export function colorWithAlpha(color: string, alpha: number): string {
  const clamped = Math.max(0, Math.min(1, alpha));
  const trimmed = color.trim();

  if (trimmed.startsWith('#')) {
    const hex = trimmed.slice(1);
    if (hex.length === 3) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      return `rgba(${r}, ${g}, ${b}, ${clamped})`;
    }
    if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      return `rgba(${r}, ${g}, ${b}, ${clamped})`;
    }
  }

  if (trimmed.startsWith('hsl(')) {
    return trimmed.replace('hsl(', 'hsla(').replace(/\)$/, `, ${clamped})`);
  }
  if (trimmed.startsWith('hsla(')) {
    return trimmed.replace(/,\s*[\d.]+\)$/, `, ${clamped})`);
  }
  if (trimmed.startsWith('rgb(')) {
    return trimmed.replace('rgb(', 'rgba(').replace(/\)$/, `, ${clamped})`);
  }
  if (trimmed.startsWith('rgba(')) {
    return trimmed.replace(/,\s*[\d.]+\)$/, `, ${clamped})`);
  }

  return trimmed;
}

interface InstanceBounds {
  groupKey: string;
  shapeIds: string[];
  seedHash: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  radius: number;
}

function isInstanceOverlayShape(shape: OverlayShape): boolean {
  return (
    (shape.kind === 'polygon' || shape.kind === 'circle') &&
    (shape.layer === 'segmentation' || shape.layer === 'flags')
  );
}

function shapeBoundingBox(shape: OverlayShape): {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
} | null {
  if (shape.kind === 'circle' && shape.points.length >= 2) {
    const [cx, cy] = shape.points[0];
    const rx = Math.max(1.5, Math.abs(shape.points[1][0]));
    const ry = Math.max(1.5, Math.abs(shape.points[1][1] ?? rx));
    return { minX: cx - rx, minY: cy - ry, maxX: cx + rx, maxY: cy + ry };
  }
  if (shape.kind === 'polygon' && shape.points.length >= 3) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < shape.points.length; i++) {
      const [px, py] = shape.points[i];
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
    }
    if (!Number.isFinite(minX)) return null;
    return { minX, minY, maxX, maxY };
  }
  return null;
}

function deterministicHash(str: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

/**
 * Assigns vivid qualitative colors to segmented instance shapes using a spatial
 * neighbor graph coloring pass so touching or closely adjacent particles always
 * receive distinct colors.
 */
export function assignNeighborDistinctColors(
  shapes: OverlayShape[],
  palette: readonly string[] = INSTANCE_PALETTE
): Map<string, string> {
  const result = new Map<string, string>();
  if (shapes.length === 0 || palette.length === 0) return result;

  // Group shapes belonging to the same objectId so multi-part outlines share one color
  const groupMap = new Map<string, InstanceBounds>();
  for (let i = 0; i < shapes.length; i++) {
    const s = shapes[i];
    if (!isInstanceOverlayShape(s)) continue;
    const bb = shapeBoundingBox(s);
    if (!bb) continue;
    const groupKey = s.objectId !== undefined ? `obj_${s.objectId}` : `shp_${s.id}`;
    const existing = groupMap.get(groupKey);
    if (!existing) {
      const radius = Math.max(2, Math.hypot(bb.maxX - bb.minX, bb.maxY - bb.minY) * 0.5);
      groupMap.set(groupKey, {
        groupKey,
        shapeIds: [s.id],
        seedHash: s.objectId !== undefined ? Math.abs(s.objectId * 2654435761) >>> 0 : deterministicHash(s.id),
        minX: bb.minX,
        minY: bb.minY,
        maxX: bb.maxX,
        maxY: bb.maxY,
        radius,
      });
    } else {
      existing.shapeIds.push(s.id);
      if (bb.minX < existing.minX) existing.minX = bb.minX;
      if (bb.minY < existing.minY) existing.minY = bb.minY;
      if (bb.maxX > existing.maxX) existing.maxX = bb.maxX;
      if (bb.maxY > existing.maxY) existing.maxY = bb.maxY;
      existing.radius = Math.max(
        2,
        Math.hypot(existing.maxX - existing.minX, existing.maxY - existing.minY) * 0.5
      );
    }
  }

  const nodes = Array.from(groupMap.values());
  const n = nodes.length;
  if (n === 0) return result;

  // Adaptive proximity margin so both touching and closely adjacent particles are linked
  const radii = nodes.map((nd) => nd.radius).sort((a, b) => a - b);
  const medianRadius = radii[Math.floor(n / 2)] ?? 16;
  const pad = Math.max(10, Math.min(48, medianRadius * 0.45));
  const cellSize = Math.max(24, Math.min(180, medianRadius * 2.5 + pad * 2));

  // Build spatial grid hash for fast O(N) neighbor discovery
  const grid = new Map<string, number[]>();
  const neighbors: Set<number>[] = Array.from({ length: n }, () => new Set<number>());

  for (let i = 0; i < n; i++) {
    const nd = nodes[i];
    const gx0 = Math.floor((nd.minX - pad) / cellSize);
    const gx1 = Math.floor((nd.maxX + pad) / cellSize);
    const gy0 = Math.floor((nd.minY - pad) / cellSize);
    const gy1 = Math.floor((nd.maxY + pad) / cellSize);

    for (let gx = gx0; gx <= gx1; gx++) {
      for (let gy = gy0; gy <= gy1; gy++) {
        const key = `${gx},${gy}`;
        const bucket = grid.get(key);
        if (bucket) {
          for (let k = 0; k < bucket.length; k++) {
            const j = bucket[k];
            if (j === i || neighbors[i].has(j)) continue;
            const other = nodes[j];
            if (
              nd.minX - pad <= other.maxX &&
              nd.maxX + pad >= other.minX &&
              nd.minY - pad <= other.maxY &&
              nd.maxY + pad >= other.minY
            ) {
              neighbors[i].add(j);
              neighbors[j].add(i);
            }
          }
          bucket.push(i);
        } else {
          grid.set(key, [i]);
        }
      }
    }
  }

  // Color highest-degree (most crowded) clusters first for minimal conflicts
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const degDiff = neighbors[b].size - neighbors[a].size;
    if (degDiff !== 0) return degDiff;
    return nodes[a].seedHash - nodes[b].seedHash;
  });

  const colorIdx = new Int32Array(n).fill(-1);
  const kColors = palette.length;

  for (let idx = 0; idx < n; idx++) {
    const u = order[idx];
    const usedCounts = new Int32Array(kColors);
    neighbors[u].forEach((v) => {
      const c = colorIdx[v];
      if (c >= 0) usedCounts[c]++;
    });

    const startOffset = nodes[u].seedHash % kColors;
    let chosen = -1;
    let bestCount = Infinity;

    for (let step = 0; step < kColors; step++) {
      const candidate = (startOffset + step) % kColors;
      const cnt = usedCounts[candidate];
      if (cnt === 0) {
        chosen = candidate;
        break;
      }
      if (cnt < bestCount) {
        bestCount = cnt;
        chosen = candidate;
      }
    }

    const finalIdx = chosen >= 0 ? chosen : startOffset;
    colorIdx[u] = finalIdx;
    const hex = palette[finalIdx];
    for (const shapeId of nodes[u].shapeIds) {
      result.set(shapeId, hex);
    }
  }

  return result;
}

export type SemanticClassKey =
  | 'normal'
  | 'agglomerate'
  | 'irregular'
  | 'outlier'
  | 'missing'
  | 'positive'
  | 'negative'
  | 'occluded'
  | 'flagged';

export interface ObjectClassMeta {
  key: SemanticClassKey;
  color: string;
  labelZh: string;
  labelEn: string;
  isPass: boolean;
}

export const CLASS_COLOR_META: Record<SemanticClassKey, ObjectClassMeta> = {
  normal: {
    key: 'normal',
    color: '#10B981', // Emerald
    labelZh: '正常 / 合格',
    labelEn: 'Normal / Pass',
    isPass: true,
  },
  positive: {
    key: 'positive',
    color: '#06B6D4', // Cyan
    labelZh: '阳性',
    labelEn: 'Positive',
    isPass: true,
  },
  negative: {
    key: 'negative',
    color: '#94A3B8', // Slate
    labelZh: '阴性',
    labelEn: 'Negative',
    isPass: true,
  },
  agglomerate: {
    key: 'agglomerate',
    color: '#F59E0B', // Amber
    labelZh: '团聚 / 粘连',
    labelEn: 'Agglomerate',
    isPass: false,
  },
  irregular: {
    key: 'irregular',
    color: '#8B5CF6', // Violet
    labelZh: '不规则形态',
    labelEn: 'Irregular',
    isPass: false,
  },
  outlier: {
    key: 'outlier',
    color: '#F43F5E', // Rose
    labelZh: '异常 / 不合格',
    labelEn: 'Outlier / Fail',
    isPass: false,
  },
  missing: {
    key: 'missing',
    color: '#EF4444', // Red
    labelZh: '缺失缺陷',
    labelEn: 'Missing',
    isPass: false,
  },
  occluded: {
    key: 'occluded',
    color: '#C084FC', // Purple
    labelZh: '部分遮挡',
    labelEn: 'Occluded',
    isPass: false,
  },
  flagged: {
    key: 'flagged',
    color: '#F43F5E', // Rose
    labelZh: '待复核 / 不合格',
    labelEn: 'Flagged / Fail',
    isPass: false,
  },
};

export function getObjectClassKey(obj?: DetectionObject): SemanticClassKey {
  if (!obj) return 'normal';
  if (obj.occluded || obj.cls === 'occluded') return 'occluded';
  if (obj.cls && obj.cls !== 'normal' && obj.cls in CLASS_COLOR_META) {
    return obj.cls as SemanticClassKey;
  }
  if (obj.flagged) return 'flagged';
  return 'normal';
}

export function getObjectClassMeta(obj?: DetectionObject): ObjectClassMeta {
  return CLASS_COLOR_META[getObjectClassKey(obj)];
}

export function getObjectClassLabel(obj: DetectionObject | undefined, lang: Lang): string {
  const meta = getObjectClassMeta(obj);
  return lang === 'zh' ? meta.labelZh : meta.labelEn;
}

export interface ClassBreakdownItem {
  key: SemanticClassKey;
  color: string;
  labelZh: string;
  labelEn: string;
  count: number;
  pct: number;
  isPass: boolean;
}

export function summarizeObjectClasses(objects: DetectionObject[]): ClassBreakdownItem[] {
  const active = objects.filter((o) => !o.excluded);
  if (active.length === 0) return [];
  const counts = new Map<SemanticClassKey, number>();
  for (const obj of active) {
    const key = getObjectClassKey(obj);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const order: SemanticClassKey[] = [
    'normal',
    'positive',
    'negative',
    'agglomerate',
    'irregular',
    'occluded',
    'outlier',
    'missing',
    'flagged',
  ];
  const out: ClassBreakdownItem[] = [];
  for (const key of order) {
    const count = counts.get(key);
    if (!count) continue;
    const meta = CLASS_COLOR_META[key];
    out.push({
      key,
      color: meta.color,
      labelZh: meta.labelZh,
      labelEn: meta.labelEn,
      count,
      pct: (count / active.length) * 100,
      isPass: meta.isPass,
    });
  }
  return out;
}

/**
 * Returns true if a summary KPI key corresponds to classification or pass/fail QC
 * (hidden by default until the user explicitly opts in to Classification / Pass-Fail QC).
 */
export function isClassificationMetricKey(key: string): boolean {
  const lower = key.toLowerCase();
  return (
    lower.includes('class_') ||
    lower.includes('flagged') ||
    lower.includes('missing_') ||
    lower.includes('positive_fraction') ||
    lower.includes('pass_rate') ||
    lower.includes('qc_')
  );
}
