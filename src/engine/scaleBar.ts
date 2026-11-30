import type { Calibration } from '../types/vexel';

export interface ScaleBarLayout {
  barPhys: number;
  barPx: number;
  label: string;
  margin: number;
  padX: number;
  padY: number;
  fontSize: number;
  barThickness: number;
  boxX: number;
  boxY: number;
  boxW: number;
  boxH: number;
  barX: number;
  barY: number;
  labelX: number;
  labelY: number;
}

/**
 * Formats a nice 1-2-5 physical value cleanly without IEEE-754 trailing noise
 * (e.g., 0.30000000000000004 -> "0.3").
 */
export function formatScaleBarValue(val: number): string {
  if (!Number.isFinite(val) || val <= 0) return '1';
  const rounded = Number(val.toPrecision(4));
  if (rounded >= 1e-4 && rounded < 1e7) {
    return String(rounded);
  }
  return rounded.toExponential(1);
}

/**
 * Computes a calibrated physical scale bar anchored strictly inside the
 * bottom-right corner of the active image frame [0..imageWidth, 0..imageHeight].
 *
 * Guarantees:
 * - Accurate physical length across any pixelSize (from 1e-10 to 1e6).
 * - Pixel width stays compact (~12%–28% of imageWidth, never intruding into the image center).
 * - Backdrop box right/bottom edges are strictly anchored to (imageWidth - margin, imageHeight - margin).
 */
export function computeScaleBarLayout(
  imageWidth: number,
  imageHeight: number,
  pixelSize: number,
  spaceUnit: Calibration['spaceUnit'] | string,
  options?: {
    measuredLabelWidth?: number;
    zoom?: number;
  }
): ScaleBarLayout {
  const safeW = Math.max(32, Number.isFinite(imageWidth) ? imageWidth : 512);
  const safeH = Math.max(32, Number.isFinite(imageHeight) ? imageHeight : 512);
  const safePxSize =
    Number.isFinite(pixelSize) && pixelSize > 0 ? Math.max(1e-12, pixelSize) : 1;

  // Target ~16% of image width; clamp strictly <= 28% so bar stays cleanly in bottom-right corner
  const targetPx = safeW * 0.16;
  const maxBarPx = Math.max(24, safeW * 0.28);
  const rawPhys = targetPx * safePxSize;
  const exp = Math.floor(Math.log10(Math.max(1e-12, rawPhys)));
  const pow = Math.pow(10, exp);

  // Pick the largest clean 1-2-5 step that fits within maxBarPx, falling back cleanly if needed
  const candidates = [10, 5, 2, 1, 0.5, 0.2, 0.1].map((m) => m * pow);
  let barPhys =
    candidates.find((c) => c / safePxSize <= maxBarPx && c >= rawPhys * 0.65) ??
    candidates.find((c) => c / safePxSize <= maxBarPx) ??
    pow;

  let barPx = barPhys / safePxSize;
  if (!Number.isFinite(barPx) || barPx <= 0) {
    barPx = targetPx;
    barPhys = barPx * safePxSize;
  } else if (barPx > maxBarPx) {
    barPx = maxBarPx;
    barPhys = barPx * safePxSize;
  }

  const label = `${formatScaleBarValue(barPhys)} ${spaceUnit}`;

  // Scale typography and margins proportionally to image size (or inversely with zoom when provided)
  const minDim = Math.min(safeW, safeH);
  const invZoom =
    options?.zoom && Number.isFinite(options.zoom) && options.zoom > 0
      ? 1 / options.zoom
      : Math.max(0.75, minDim / 520);

  const fontSize = Math.max(8, Math.min(minDim * 0.045, 11 * invZoom));
  const barThickness = Math.max(1.5, Math.min(minDim * 0.012, 2.5 * invZoom));
  const padX = Math.max(4, Math.min(minDim * 0.03, 7 * invZoom));
  const padY = Math.max(3, Math.min(minDim * 0.025, 5 * invZoom));
  const gap = Math.max(2.5, fontSize * 0.35);
  const margin = Math.max(6, Math.min(minDim * 0.045, 14 * invZoom));

  const estTextW = options?.measuredLabelWidth ?? label.length * fontSize * 0.62;
  const contentW = Math.max(barPx, estTextW);
  const boxW = Math.min(safeW - margin * 2, contentW + padX * 2);
  const boxH = padY + fontSize + gap + barThickness + padY;

  // Strictly anchor to bottom-right corner of the image frame
  const boxX = Math.max(margin, safeW - margin - boxW);
  const boxY = Math.max(margin, safeH - margin - boxH);

  const clampedBarPx = Math.min(barPx, Math.max(8, boxW - padX * 2));
  const barX = boxX + (boxW - clampedBarPx) * 0.5;
  const barY = boxY + boxH - padY - barThickness;
  const labelX = boxX + boxW * 0.5;
  const labelY = barY - gap;

  return {
    barPhys,
    barPx: clampedBarPx,
    label,
    margin,
    padX,
    padY,
    fontSize,
    barThickness,
    boxX,
    boxY,
    boxW,
    boxH,
    barX,
    barY,
    labelX,
    labelY,
  };
}
