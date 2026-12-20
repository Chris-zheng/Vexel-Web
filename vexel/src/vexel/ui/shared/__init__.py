"""Shared scientific desktop UI foundation (SEM, Fluorescence, Droplet)."""

from vexel.ui.shared.command_stack import CommandStack
from vexel.ui.shared.histogram_lut import HistogramData, HistogramLutWidget, compute_histogram
from vexel.ui.shared.job_queue import AsyncJobQueue, BatchJobResult, CancellationToken
from vexel.ui.shared.pyramid_canvas import (
    PYRAMID_PIXEL_THRESHOLD,
    PyramidImageSource,
    PyramidRenderStats,
    PyramidViewportController,
    run_tiled_pyramid_segmentation,
)
from vexel.ui.shared.qc_audit_dialog import QcAuditDialog
from vexel.ui.shared.sync_canvas import CanvasSyncGroup

__all__ = [
    "AsyncJobQueue",
    "BatchJobResult",
    "CancellationToken",
    "CanvasSyncGroup",
    "CommandStack",
    "HistogramData",
    "HistogramLutWidget",
    "PYRAMID_PIXEL_THRESHOLD",
    "PyramidImageSource",
    "PyramidRenderStats",
    "PyramidViewportController",
    "QcAuditDialog",
    "compute_histogram",
    "run_tiled_pyramid_segmentation",
]
