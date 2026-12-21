"""Unified GUI & programmatic ecosystem interop actions (ImageJ/Fiji ROI, QuPath GeoJSON, OME-Zarr Labels)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from qtpy.QtWidgets import QFileDialog, QMessageBox

from vexel.i18n import tr
from vexel.io.interop import (
    geojson_to_labels,
    imagej_zip_to_labels,
    labels_to_geojson,
    labels_to_imagej_zip,
    write_ome_zarr_labels,
)


def export_labels_interop(
    labels: np.ndarray,
    dest: str | Path,
    *,
    image: np.ndarray | None = None,
    properties_by_id: dict[int, dict[str, Any]] | None = None,
    classification_name: str = "Object",
    name: str = "segmentation",
) -> Path:
    """Export 2D/3D integer labels by file suffix: ``.zip`` (ImageJ ROI), ``.geojson`` (QuPath), or ``.zarr`` (OME-Zarr)."""
    p = Path(dest)
    suf = p.suffix.lower()
    lab = np.asarray(labels)
    if suf == ".zip":
        return labels_to_imagej_zip(lab if lab.ndim == 2 else lab[0], p)
    if suf in (".geojson", ".json"):
        return labels_to_geojson(
            lab if lab.ndim == 2 else lab[0],
            p,
            properties_by_id=properties_by_id,
            classification_name=classification_name,
        )
    if suf == ".zarr" or p.name.endswith(".ome.zarr"):
        if not p.exists() and image is not None:
            from vexel.core.pyramid import build_pyramid

            img = np.asarray(image)
            axes = "YX" if img.ndim == 2 else ("CYX" if img.ndim == 3 else "CZYX"[-img.ndim :])
            build_pyramid(img, p, axes=axes, levels=2)
        return write_ome_zarr_labels(p, lab, name=name)
    raise ValueError(f"Unsupported interop export format: {p.name} (expected .zip, .geojson, or .ome.zarr)")


def import_labels_interop(src: str | Path, shape: tuple[int, int]) -> np.ndarray:
    """Import 2D integer labels from ImageJ ``.zip`` ROI archive or QuPath ``.geojson``."""
    p = Path(src)
    suf = p.suffix.lower()
    if suf == ".zip":
        return imagej_zip_to_labels(p, shape)
    if suf in (".geojson", ".json"):
        lab, _meta = geojson_to_labels(p, shape)
        return lab
    raise ValueError(f"Unsupported interop import format: {p.name} (expected .zip or .geojson)")


def add_interop_menu_actions(
    menu: Any,
    parent: Any,
    *,
    get_labels: Callable[[], np.ndarray | None],
    get_image: Callable[[], np.ndarray | None] | None = None,
    get_default_stem: Callable[[], str] | None = None,
    classification_name: str = "Object",
    on_exported: Callable[[Path, str], None] | None = None,
) -> dict[str, Any]:
    """Attach a unified ``生态格式导出`` submenu (Fiji ROI / QuPath GeoJSON / OME-Zarr Labels) to ``menu``."""
    sub = menu.addMenu(tr("导出标注（Fiji / QuPath / OME-Zarr）"))
    actions: dict[str, Any] = {}

    def _run(fmt_key: str, title: str, suffix: str, filt: str, pick_dir: bool = False) -> None:
        lab = get_labels()
        if lab is None or np.asarray(lab).max() <= 0:
            QMessageBox.information(parent, tr("无法导出标注"), tr("当前没有可导出的分割标签（请先运行分割）。"))
            return
        stem = get_default_stem() if get_default_stem is not None else "vexel_labels"
        default_path = f"{stem}{suffix}"
        if pick_dir:
            chosen = QFileDialog.getExistingDirectory(parent, tr(title), str(Path(default_path).parent))
            if not chosen:
                return
            dest = Path(chosen) / f"{Path(stem).name}.ome.zarr"
        else:
            chosen, _ = QFileDialog.getSaveFileName(parent, tr(title), default_path, filt)
            if not chosen:
                return
            dest = Path(chosen)
            if not dest.suffix:
                dest = dest.with_suffix(suffix)
        img = get_image() if get_image is not None else None
        out = export_labels_interop(lab, dest, image=img, classification_name=classification_name)
        if on_exported is not None:
            on_exported(out, fmt_key)

    for key, label, suffix, filt, is_dir in (
        ("imagej", tr("ImageJ / Fiji ROI (.zip)…"), ".rois.zip", "ImageJ ROI (*.zip)", False),
        ("geojson", tr("QuPath GeoJSON (.geojson)…"), ".geojson", "GeoJSON (*.geojson *.json)", False),
        ("ome_zarr", tr("OME-Zarr Labels (.ome.zarr)…"), ".ome.zarr", "", True),
    ):
        act = sub.addAction(label)
        act.triggered.connect(lambda _c=False, k=key, lbl=label, s=suffix, f=filt, d=is_dir: _run(k, lbl, s, f, d))
        actions[key] = act
    return actions


__all__ = ["add_interop_menu_actions", "export_labels_interop", "import_labels_interop"]
