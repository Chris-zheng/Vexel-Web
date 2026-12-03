import type { TrainingRoiBox } from '../../types/vexel';
import { computeScaleBarLayout } from '../../engine/scaleBar';

/**
 * Draw numbered multi-ROI deep-learning training frames (`ROI #1`, `ROI #2`, ...)
 * on the active Canvas2D image coordinate plane.
 */
export function drawTrainingRoiOverlays(
  ctx: CanvasRenderingContext2D,
  trainingRois: TrainingRoiBox[],
  activeTrainingRoiId: string | null | undefined,
  zoom: number
): void {
  if (trainingRois.length === 0) return;

  for (const box of trainingRois) {
    const { x, y, width, height } = box.rect;
    const isActive = activeTrainingRoiId === box.id;

    ctx.save();
    ctx.strokeStyle = isActive ? '#F59E0B' : '#FBBF24';
    ctx.lineWidth = (isActive ? 2.4 : 1.6) / zoom;
    ctx.setLineDash([6 / zoom, 4 / zoom]);
    ctx.strokeRect(x, y, width, height);
    ctx.setLineDash([]);

    ctx.fillStyle = isActive ? 'rgba(245, 158, 11, 0.10)' : 'rgba(245, 158, 11, 0.04)';
    ctx.fillRect(x, y, width, height);

    // Corner ticks
    const tick = Math.min(12 / zoom, width * 0.25, height * 0.25);
    ctx.strokeStyle = isActive ? '#FDE68A' : '#F59E0B';
    ctx.lineWidth = 2.2 / zoom;
    ctx.beginPath();
    ctx.moveTo(x, y + tick);
    ctx.lineTo(x, y);
    ctx.lineTo(x + tick, y);
    ctx.moveTo(x + width - tick, y);
    ctx.lineTo(x + width, y);
    ctx.lineTo(x + width, y + tick);
    ctx.moveTo(x, y + height - tick);
    ctx.lineTo(x, y + height);
    ctx.lineTo(x + tick, y + height);
    ctx.moveTo(x + width - tick, y + height);
    ctx.lineTo(x + width, y + height);
    ctx.lineTo(x + width, y + height - tick);
    ctx.stroke();

    // Compact ROI tag at top-left
    const tag = `${box.label} (${width}×${height})`;
    ctx.font = `600 ${Math.max(9.5, 10.5 / zoom)}px "JetBrains Mono", monospace`;
    const tw = ctx.measureText(tag).width;
    const padX = 5 / zoom;
    const tagH = 15 / zoom;
    const tagY = y > tagH + 4 / zoom ? y - tagH - 3 / zoom : y + 3 / zoom;
    ctx.fillStyle = 'rgba(7, 10, 18, 0.88)';
    ctx.fillRect(x, tagY, tw + padX * 2, tagH);
    ctx.strokeStyle = isActive ? 'rgba(245, 158, 11, 0.95)' : 'rgba(251, 191, 36, 0.65)';
    ctx.lineWidth = 1 / zoom;
    ctx.strokeRect(x, tagY, tw + padX * 2, tagH);
    ctx.fillStyle = '#FDE68A';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(tag, x + padX, tagY + 11 / zoom);
    ctx.restore();
  }
}

/**
 * Draw the calibrated physical scale bar anchored strictly to the bottom-right corner
 * of the active image plane.
 */
export function drawAnchoredScaleBar(
  ctx: CanvasRenderingContext2D,
  viewWidth: number,
  viewHeight: number,
  pixelSize: number,
  spaceUnit: string,
  zoom: number
): void {
  const prelimScale = computeScaleBarLayout(viewWidth, viewHeight, pixelSize, spaceUnit, { zoom });
  ctx.font = `600 ${prelimScale.fontSize}px "JetBrains Mono", monospace`;
  const measuredTextW = ctx.measureText(prelimScale.label).width;
  const sb = computeScaleBarLayout(viewWidth, viewHeight, pixelSize, spaceUnit, {
    zoom,
    measuredLabelWidth: measuredTextW,
  });

  ctx.fillStyle = 'rgba(7, 10, 18, 0.78)';
  ctx.fillRect(sb.boxX, sb.boxY, sb.boxW, sb.boxH);
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(sb.barX, sb.barY, sb.barPx, sb.barThickness);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(sb.label, sb.labelX, sb.labelY);
}
