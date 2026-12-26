"""SEM Tilt 3D surface reconstruction, stereo rendering and export controller (M1.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, Signal
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import QDoubleSpinBox, QFileDialog, QTableWidgetItem

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.workflow import TAB_3D


class _TiltJob(QObject):
    done = Signal(object, str)
    failed = Signal(str)

    def __init__(self, spec: Any, path: Path, key: str) -> None:
        super().__init__()
        self.spec, self.path, self.key = spec, path, key

    def run(self) -> None:
        from vexel.packs.sem.tilt3d import run_spec

        try:
            self.done.emit(run_spec(self.spec, self.path), self.key)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"{type(e).__name__}: {e}")


class SemTilt3DMixin:
    """Tilt-pair 3D reconstruction, 2.5D/anaglyph display and mesh export for SemWindow."""

    _tilt_thread: Any = None  # QThread reconstructing in 3D (this panel's own)
    _tilt_job: Any = None  # _TiltJob on it

    def _tilt_running(self) -> bool:
        return self._tilt_thread is not None

    @staticmethod
    def _recon_key(spec: Any) -> str:
        """What the reconstruction itself depends on (profiles, steps and levelling do not)."""
        return json.dumps(spec.model_dump(include={"reference_tilt", "views", "axis", "attachment", "smooth", "min_confidence"}), sort_keys=True)

    def _tilt_spec(self: Any) -> Any:
        from vexel.packs.sem.tilt3d import Tilt3DSpec

        if self.ms.tilt3d is None:
            from vexel.packs.sem.tilt3d import stage_tilt

            t = stage_tilt(self.path) if self.path else None
            self.ms.tilt3d = Tilt3DSpec(reference_tilt=t or 0.0)
        return self.ms.tilt3d

    def add_tilt_views(self: Any, paths: list[str | Path], tilts: list[float] | None = None) -> None:
        """Add views of this place at other tilts (angles from the metadata unless given)."""
        from vexel.packs.sem.calibrate import file_sha256
        from vexel.packs.sem.tilt3d import TiltView, stage_tilt

        if self.ms is None or self.path is None:
            return
        self._push_undo()
        spec = self._tilt_spec()
        for i, p in enumerate(paths):
            p = Path(p)
            t = tilts[i] if tilts else stage_tilt(p)
            try:
                rel = str(p.resolve().relative_to(self.path.resolve().parent))
            except ValueError:
                rel = str(p.resolve())
            spec.views.append(TiltView(file=rel, sha256=file_sha256(p), tilt=float(t) if t is not None else 0.0))
            if t is None:
                self.say(tr(f"{p.name} 的元数据中没有倾角：请在表中填写"))
        self._update_3d_tab()
        self.tabs.setCurrentIndex(TAB_3D)
        self._changed()

    def _choose_tilt_views(self: Any) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            tr("选择同一位置其他倾角的图"),
            str(self.path.parent if self.path else ""),
            tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"),
        )
        paths = [p for p in paths if Path(p) != self.path]
        if paths:
            self.add_tilt_views(paths)

    def _remove_tilt_view(self: Any) -> None:
        row = self.tilt_table.currentRow()
        if self.ms is None or self.ms.tilt3d is None or row < 1:
            return
        self._push_undo()
        self.ms.tilt3d.views.pop(row - 1)
        self._changed()

    def _clear_tilt(self: Any) -> None:
        if self.ms is None or self.ms.tilt3d is None:
            return
        self._push_undo()
        self.ms.tilt3d = None
        self.tilt_result, self._tilt_key = None, None
        self.surface_view.set_surface(None)
        self.surface_view.set_tilt_pair(None)
        self._surface_key = None
        self.tilt_show.setCurrentIndex(self.tilt_show.findData("image"))
        self._changed()

    _filling_tilt = False

    def _fill_tilt_table(self: Any) -> None:
        spec = self.ms.tilt3d if self.ms is not None else None
        self._filling_tilt = True
        rows = [] if spec is None else [(self.path.name if self.path else tr("本图"), spec.reference_tilt, True)] + [
            (Path(v.file).name, v.tilt, False) for v in spec.views
        ]
        self.tilt_table.setRowCount(len(rows))
        for i, (name, tilt, ref) in enumerate(rows):
            cell = QTableWidgetItem(name + (" · " + tr("参考") if ref else ""))
            cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tilt_table.setItem(i, 0, cell)
            spin = self.tilt_table.cellWidget(i, 1)
            if not isinstance(spin, QDoubleSpinBox):
                spin = QDoubleSpinBox()
                spin.setRange(-90, 90)
                spin.setDecimals(2)
                spin.valueChanged.connect(lambda value, r=i: self._tilt_angle_edited(r, value))
                self.tilt_table.setCellWidget(i, 1, spin)
            spin.blockSignals(True)
            spin.setValue(tilt)
            spin.blockSignals(False)
        if spec is not None:
            for w, value in ((self.tilt_axis, spec.axis), (self.tilt_smooth, spec.smooth), (self.tilt_conf, spec.min_confidence)):
                w.blockSignals(True)
                w.setValue(value)
                w.blockSignals(False)
            self.tilt_level.blockSignals(True)
            self.tilt_level.setCurrentIndex(self.tilt_level.findData(spec.level))
            self.tilt_level.blockSignals(False)
        k = 1e-9 if self.ms is not None and self.ms.scale.pixel_size else 1.0
        self.tilt_cutoff.blockSignals(True)
        self.tilt_cutoff.setSuffix(" nm" if k != 1.0 else tr(" 像素"))
        self.tilt_cutoff.setValue((spec.cutoff / k) if spec is not None else 0.0)
        self.tilt_cutoff.blockSignals(False)
        self._filling_tilt = False

    def _tilt_cutoff_edited(self: Any, value: float) -> None:
        if self._filling_tilt or self.ms is None or self.ms.tilt3d is None:
            return
        k = 1e-9 if self.ms.scale.pixel_size else 1.0
        self._push_undo()
        self.ms.tilt3d.cutoff = float(value) * k
        self._changed()

    def _tilt_angle_edited(self: Any, row: int, value: float) -> None:
        if self._filling_tilt or self.ms is None or self.ms.tilt3d is None:
            return
        self._push_undo()
        if row == 0:
            self.ms.tilt3d.reference_tilt = float(value)
        elif row - 1 < len(self.ms.tilt3d.views):
            self.ms.tilt3d.views[row - 1].tilt = float(value)
        self._changed()

    def run_tilt3d(self: Any, wait: bool | None = None) -> Any:
        """Reconstruct the height map with the panel's settings (kept in the record)."""
        if self.ms is None or self.path is None or self.ms.tilt3d is None or not self.ms.tilt3d.views:
            return None
        spec = self.ms.tilt3d
        new = {
            "axis": float(self.tilt_axis.value()),
            "level": int(self.tilt_level.currentData()),
            "smooth": float(self.tilt_smooth.value()),
            "min_confidence": float(self.tilt_conf.value()),
        }
        if any(getattr(spec, k) != v for k, v in new.items()):
            from vexel.packs.sem import measure_io

            self._push_undo()
            for k, v in new.items():
                setattr(spec, k, v)
            measure_io.autosave(self.ms)
        key = self._recon_key(spec)
        if wait if wait is not None else self._sync:
            from vexel.packs.sem.tilt3d import run_spec

            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                res = run_spec(spec, self.path)
            except (ValueError, OSError) as e:
                QGuiApplication.restoreOverrideCursor()
                self.tilt_info.setText(tr(f"无法重建：{e}"))
                return None
            QGuiApplication.restoreOverrideCursor()
            self._tilt_done(res, key)
            return res
        if self._tilt_thread is not None:
            return None
        self.tilt_info.setText(tr("正在重建高度图…"))
        self._tilt_thread = QThread()
        self._tilt_job = _TiltJob(spec.model_copy(deep=True), self.path, key)
        self._tilt_job.moveToThread(self._tilt_thread)
        self._tilt_thread.started.connect(self._tilt_job.run)
        self._tilt_job.done.connect(self._tilt_done)
        self._tilt_job.failed.connect(self._tilt_failed)
        threads.start(self._tilt_thread, self._tilt_job)
        self._set_buttons()
        return None

    def _end_tilt(self: Any) -> None:
        if self._tilt_thread is not None:
            self._tilt_thread.quit()
            self._tilt_thread.wait()
            self._tilt_thread, self._tilt_job = None, None
        self._set_buttons()

    def _tilt_done(self: Any, res: Any, key: str) -> None:
        self._end_tilt()
        self.tilt_result, self._tilt_key = res, key
        self.surface_view.set_tilt_pair(None)
        if self.tilt_show.currentData() == "image":
            self.tilt_show.setCurrentIndex(self.tilt_show.findData("height"))
        self._update_3d_tab()
        self.tabs.setCurrentIndex(TAB_3D)
        self._refresh()

    def _tilt_shape(self: Any, tool: str, points: list[list[float]]) -> None:
        if self.ms is None or self.ms.tilt3d is None:
            return
        (x0, y0), (x1, y1) = points
        if tool == "hprofile":
            self.set_tool("pan")
            self._push_undo()
            self.ms.tilt3d.profiles.append([[x0, y0], [x1, y1]])
            self._changed()
            return
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        if tool == "box_lower":
            self._box_first = box
            self.view.show_region(box)
            self.set_tool("box_upper")
            self.say(tr("再框选上平面"))
            return
        self.set_tool("pan")
        self.view.show_region(None)
        if self._box_first is not None:
            self._push_undo()
            self.ms.tilt3d.steps.append({"lower": self._box_first, "upper": box})
            self._box_first = None
            self._changed()

    def _start_step(self: Any) -> None:
        self._box_first = None
        self.set_tool("box_lower")
        self.say(tr("先框选下平面：点击两个对角"))

    def add_step_height(self: Any, lower: list[float], upper: list[float]) -> None:  # tests and scripts
        self._push_undo()
        self.ms.tilt3d.steps.append({"lower": lower, "upper": upper})
        self._changed()

    def add_height_profile(self: Any, a: list[float], b: list[float]) -> None:  # tests and scripts
        self._push_undo()
        self.ms.tilt3d.profiles.append([a, b])
        self._changed()

    def _refresh_tilt(self: Any) -> None:
        from vexel.packs.sem.tilt3d import analyse

        if self.ms is None:
            return
        self._fill_tilt_table()
        spec = self.ms.tilt3d
        res = self.tilt_result
        if spec is None or res is None:
            self.tilt_info.setText("" if spec is None else tr("添加倾转图后点“重建高度图”"))
            self.tilt_notes.hide()
            self.height_plot.hide()
            self._show_tilt_picture()
            return
        stale = self._tilt_key != self._recon_key(spec)
        res = analyse(res.hm, spec, res.warnings)
        self.tilt_result = res
        hm = res.hm
        unit, f = ("nm", 1e-9) if hm.pixel_size else (tr("像素"), 1.0)
        valid = hm.valid
        lines = []
        if valid.any():
            zr = float(np.percentile(res.z[valid], 99) - np.percentile(res.z[valid], 1))
            lines.append(tr(f"高度范围（1–99%）：<b>{zr / f:.4g} {unit}</b>；可靠像素 {valid.mean():.0%}；不确定度中位数 {np.median(hm.uncertainty[valid]) / f:.3g} {unit}"))
        r = res.roughness
        if r:
            lines.append(tr("粗糙度 · ISO 25178，校平后：") + tr("，").join(f"{k} <b>{r[k] / f:.4g}</b> {unit}" for k in ("Sa", "Sq", "Sz")) + tr(f"，Ssk {r['Ssk']:.3f}，Sku {r['Sku']:.3f}"))
        for i, st in enumerate(res.steps, start=1):
            lines.append(tr(f"台阶 {i}：") + (st["error"] if "error" in st else f"<b>{st['step'] / f:.4g} ± {st['uncertainty'] / f:.2g} {unit}</b>"))
        for i, p in enumerate(res.profiles, start=1):
            lines.append(tr(f"剖面 {i}：高差 {np.ptp(p['height']) / f:.4g} {unit}"))
            pr = p.get("roughness") or {}
            if pr:
                lines.append("&nbsp;&nbsp;" + tr("，").join(f"{q} <b>{pr[q] / f:.4g}</b> {unit}" for q in ("Ra", "Rq", "Rz")) + tr(f"（ISO 21920，λc {pr['cutoff'] / f:.4g} {unit}）"))
        if hm.pairs:
            lines.append(tr("倾角对：") + tr("；").join(tr(f"{p['tilt_reference']:g}° / {p['tilt']:g}°（匹配 {p['match']:.2f}）") for p in hm.pairs))
        if stale:
            lines.insert(0, tr("<b>倾角、图像或设置已改变：点“重建高度图”更新</b>"))
        self.tilt_info.setText("<br>".join(lines))
        self.tilt_notes.setText("\n".join(f"• {tr(w)}" for w in res.warnings))
        self.tilt_notes.setVisible(bool(res.warnings))
        if res.profiles:
            p = res.profiles[-1]
            self.height_plot.show()
            self.height_plot.show_profile({"profile": p["height"], "distance": p["distance"], "edges": [], "polarity": []})
        else:
            self.height_plot.hide()
        self._show_tilt_picture()
        shapes = [("polyline", [list(a), list(b)], "#f472b6", tuple(b), f"H{i}") for i, (a, b) in enumerate(spec.profiles, start=1)]
        for i, st in enumerate(spec.steps, start=1):
            for key, colour in (("lower", "#22d3ee"), ("upper", "#facc15")):
                x0, y0, x1, y1 = st[key]
                shapes.append(("polygon", [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], colour, (x0, y0), f"S{i}{'↓' if key == 'lower' else '↑'}"))
        self._show_auto(shapes)

    def _show_tilt_picture(self: Any) -> None:
        from vexel.packs.sem.tilt3d import colour

        res, mode = self.tilt_result, self.tilt_show.currentData() if hasattr(self, "tilt_show") else "image"
        self._sync_image_stack()
        if res is not None and mode in ("surface", "stereo_height", "stereo_tilt"):
            self._show_surface(res, mode)
            return
        if res is None or mode == "image" or self.image is None:
            if self.result is not None:
                self.view.set_picture(self.result.display, self.result.original)
            return
        hm = res.hm
        if mode == "height":
            pic = colour(res.z, hm.valid)
        else:
            g = (np.clip(hm.confidence, 0, 1) * 255).astype(np.uint8)
            pic = np.stack([g, g, g], -1)
        full = np.zeros((*self.image.shape, 3), np.uint8)
        full[: pic.shape[0], : pic.shape[1]] = pic
        if self.result is not None and pic.shape[0] < self.image.shape[0]:
            bar = self.result.display[pic.shape[0] :]
            full[pic.shape[0] :] = np.stack([bar] * 3, -1)
        self.view.set_picture(full, self.result.original if self.result is not None else None)

    def _sync_image_stack(self: Any) -> None:
        """The 3D view takes the image area only on the 三维 page, with a 3D picture chosen."""
        mode = self.tilt_show.currentData() if hasattr(self, "tilt_show") else "image"
        three_d = mode in ("surface", "stereo_height", "stereo_tilt") and self.tilt_result is not None and self.tabs.currentIndex() == TAB_3D
        self.image_stack.setCurrentWidget(self.surface_view if three_d else self.view)
        if hasattr(self, "tilt3d_row"):
            self.tilt3d_row.setVisible(mode in ("surface", "stereo_height", "stereo_tilt") and self.tilt_result is not None)
            self.tilt_texture.setEnabled(mode != "stereo_tilt")
            self.tilt_swap.setVisible(mode != "surface")

    def _show_surface(self: Any, res: Any, mode: str) -> None:
        hm = res.hm
        texture = None
        if self.tilt_texture.currentData() == "image" and self.image is not None:
            texture = np.asarray(self.image)[: res.z.shape[0], : res.z.shape[1]]
            if texture.ndim == 3:
                texture = texture[..., :3].mean(-1)
        key = (id(res), self.tilt_texture.currentData())
        if getattr(self, "_surface_key", None) != key:
            self._surface_key = key
            self.surface_view.set_surface(res.z, hm.valid, hm.sx, hm.sy, texture)
        if mode == "stereo_tilt" and not self.surface_view.has_pair:
            self.surface_view.set_tilt_pair(self._tilt_pair())
        self.surface_view.set_mode(mode)

    def _tilt_pair(self: Any) -> tuple[np.ndarray, np.ndarray] | None:
        from vexel.packs.sem.tilt3d import load_views, tilt_stereo

        spec = self.ms.tilt3d if self.ms is not None else None
        if spec is None or not spec.views or self.path is None:
            return None
        try:
            images, tilts, _cal, _w = load_views(spec, self.path)
        except (OSError, ValueError):
            return None
        far = max(range(1, len(tilts)), key=lambda i: abs(tilts[i] - tilts[0]))
        a, b = (0, far) if tilts[0] <= tilts[far] else (far, 0)
        return tilt_stereo(images[a], images[b], axis=spec.axis)

    def _tilt_sheet(self: Any, path: Path) -> None:
        import pandas as pd

        res = self.tilt_result
        hm = res.hm
        unit, f = ("nm", 1e-9) if hm.pixel_size else ("px", 1.0)
        rows = [
            {"quantity": f"{k} ({unit})" if k in ("Sa", "Sq", "Sp", "Sv", "Sz") else k, "value": v / f if k in ("Sa", "Sq", "Sp", "Sv", "Sz") else v}
            for k, v in res.roughness.items()
        ]
        rows += [
            {
                "quantity": f"step {i} ({unit})",
                "value": st.get("step", float("nan")) / f,
                "uncertainty": st.get("uncertainty", float("nan")) / f,
                "lower box": str(st["lower"]),
                "upper box": str(st["upper"]),
            }
            for i, st in enumerate(res.steps, start=1)
        ]
        rows += [
            {"quantity": "reliable fraction", "value": float(hm.valid.mean())},
            {"quantity": "tilts (°)", "value": ", ".join(f"{p['tilt_reference']:g}/{p['tilt']:g}" for p in hm.pairs)},
        ]
        with pd.ExcelWriter(path, engine="openpyxl", mode="a") as xw:
            pd.DataFrame(rows).to_excel(xw, sheet_name=tr("三维"), index=False)

    def _export_tilt(self: Any) -> None:
        if self.tilt_result is None or self.path is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self,
            tr("导出三维"),
            str(self.path.with_name(self.path.stem + "_height")),
            ";;".join(tr(f) for f, _k in self._TILT_FILTERS),
        )
        if path:
            kind = next((k for f, k in self._TILT_FILTERS if tr(f) == chosen), None)
            self.export_tilt(path, kind)

    _TILT_FILTERS = (
        ("高度图 TIFF (*.tif)", None),
        ("STL 网格 (*.stl)", None),
        ("OBJ 网格 (*.obj)", None),
        ("GLB 三维模型，带贴图（PowerPoint、浏览器） (*.glb)", None),
        ("彩色高度图 PNG (*.png)", "height"),
        ("三维视图 PNG (*.png)", "view"),
        ("红青立体 PNG (*.png)", "anaglyph"),
        ("左右并排立体 PNG (*.png)", "pair"),
        ("摆动立体 GIF (*.gif)", None),
        ("剖面 CSV (*.csv)", None),
    )

    def export_tilt(self: Any, path: str | Path, kind: str | None = None) -> Path | None:
        from PIL import Image

        from vexel.packs.sem import tilt3d as T

        res = self.tilt_result
        if res is None:
            return None
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in (".tif", ".tiff"):
            out = T.save_tiff(res.hm, path, res.z, {"reference": self.path.name if self.path else None})
        elif suffix in (".stl", ".obj"):
            out = T.save_mesh(res.hm, path, res.z)
        elif suffix == ".glb":
            texture = None
            if self.tilt_texture.currentData() == "image" and self.image is not None:
                texture = np.asarray(self.image)[: res.z.shape[0], : res.z.shape[1]]
            out = T.save_glb(res.hm, path, res.z, texture, exaggeration=self.surface_view.exaggeration)
        elif suffix == ".gif" or (suffix == ".png" and kind in ("view", "anaglyph", "pair")):
            mode = self.tilt_show.currentData()
            self._show_surface(res, mode if mode in ("surface", "stereo_height", "stereo_tilt") else "surface")
            sv = self.surface_view
            if suffix == ".png" and kind == "view":
                Image.fromarray(sv.picture(size=1200)).save(path)
            else:
                pair = sv.stereo_pair(size=1000)
                if pair is None:
                    raise ValueError("no stereo pair")
                left, right = pair
                if suffix == ".gif":
                    frames = [Image.fromarray(x).convert("RGB") for x in (left, right)]
                    frames[0].save(path, save_all=True, append_images=frames[1:], duration=140, loop=0)
                elif kind == "anaglyph":
                    Image.fromarray(T.anaglyph(left, right)).save(path)
                else:
                    gap = np.zeros((left.shape[0], 16, *left.shape[2:]), np.uint8)
                    Image.fromarray(np.concatenate([left, gap, right], 1)).save(path)
            if mode not in ("surface", "stereo_height", "stereo_tilt"):
                self._sync_image_stack()
            out = path
        elif suffix == ".png":
            Image.fromarray(T.colour(res.z, res.hm.valid)).save(path)
            out = path
        elif suffix == ".csv":
            import pandas as pd

            rows = [
                {"profile": i, "distance": d, "height": h, "confidence": c}
                for i, p in enumerate(res.profiles, start=1)
                for d, h, c in zip(p["distance"], p["height"], p["confidence"])
            ]
            pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
            out = path
        else:
            raise ValueError(f"unknown export type: {suffix}")
        self.say(tr(f"已导出：{Path(out).name}"))
        return Path(out)
