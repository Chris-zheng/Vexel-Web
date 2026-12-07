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
    // Subtle warm tint inside the training ROI
    ctx.fillStyle = isActive ? 'rgba(245, 158, 11, 0.12)' : 'rgba(245, 158, 11, 0.05)';
    ctx.fillRect(x, y, width, height);

    // High-contrast dark outer halo so ROI border never fades on bright TEM/optical backgrounds
    ctx.strokeStyle = 'rgba(2, 6, 23, 0.92)';
    ctx.lineWidth = (isActive ? 5.6 : 4.2) / zoom;
    ctx.setLineDash([]);
    ctx.strokeRect(x, y, width, height);

    // Vivid primary dashed border
    ctx.strokeStyle = isActive ? '#FDE047' : '#F59E0B';
    ctx.lineWidth = (isActive ? 3.2 : 2.4) / zoom;
    ctx.setLineDash([9 / zoom, 5 / zoom]);
    ctx.strokeRect(x, y, width, height);
    ctx.setLineDash([]);

    // Bold corner L-brackets with dark backing
    const tick = Math.min(18 / zoom, width * 0.28, height * 0.28);
    const drawCornerBrackets = () => {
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
    };
    ctx.strokeStyle = 'rgba(2, 6, 23, 0.92)';
    ctx.lineWidth = (isActive ? 6.0 : 4.8) / zoom;
    drawCornerBrackets();
    ctx.strokeStyle = isActive ? '#FEF08A' : '#FBBF24';
    ctx.lineWidth = (isActive ? 3.2 : 2.6) / zoom;
    drawCornerBrackets();

    // Crisp square corner handles
    const hs = (isActive ? 6.4 : 5.2) / zoom;
    const corners: [number, number][] = [
      [x, y],
      [x + width, y],
      [x, y + height],
      [x + width, y + height],
    ];
    ctx.fillStyle = isActive ? '#FEF9C3' : '#FDE68A';
    ctx.strokeStyle = '#0F172A';
    ctx.lineWidth = 1.4 / zoom;
    for (const [cx, cy] of corners) {
      ctx.fillRect(cx - hs * 0.5, cy - hs * 0.5, hs, hs);
      ctx.strokeRect(cx - hs * 0.5, cy - hs * 0.5, hs, hs);
    }

    // High-contrast ROI header tag at top-left
    const tag = `${box.label} (${width}×${height})`;
    ctx.font = `700 ${Math.max(10, 11 / zoom)}px "JetBrains Mono", monospace`;
    const tw = ctx.measureText(tag).width;
    const padX = 7 / zoom;
    const accentW = 3.5 / zoom;
    const tagH = 18 / zoom;
    const tagY = y > tagH + 5 / zoom ? y - tagH - 4 / zoom : y + 4 / zoom;
    ctx.fillStyle = 'rgba(2, 6, 23, 0.94)';
    ctx.fillRect(x, tagY, tw + padX * 2 + accentW, tagH);
    ctx.fillStyle = isActive ? '#FDE047' : '#F59E0B';
    ctx.fillRect(x, tagY, accentW, tagH);
    ctx.strokeStyle = isActive ? '#FDE047' : 'rgba(251, 191, 36, 0.9)';
    ctx.lineWidth = 1.4 / zoom;
    ctx.strokeRect(x, tagY, tw + padX * 2 + accentW, tagH);
    ctx.fillStyle = '#FEF9C3';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(tag, x + accentW + padX, tagY + 13 / zoom);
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
