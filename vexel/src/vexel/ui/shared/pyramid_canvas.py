"""Viewport-driven multi-resolution pyramid renderer with LRU tile caching (P2 M2.1).

Keeps QGraphicsScene coordinates in level-0 pixels so manual measurements, segmentation
overlays, and ROI boxes stay 1:1 aligned while ultra-large (>100 MP) images stream only
the visible tiles at the resolution matching the current zoom level.

Shared by SEM (one grey plane, a display LUT) and 荧光细胞 (``channels=True``: ``(C, Y, X)``
levels coloured per tile by a ``render`` function; ``MappedSource`` derives tiles such as label
outlines with a halo). A controller can sit at an ``origin`` in the scene (the side-by-side
tiles) and under a ``parent`` item (a layer whose visibility, opacity or clip its tiles follow).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import dask.array as da
import numpy as np
from qtpy.QtCore import QRectF
from qtpy.QtGui import QImage, QPixmap
from qtpy.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from vexel.ui.shared.histogram_lut import apply_window_lut

PYRAMID_PIXEL_THRESHOLD = 40_000_000  # >40 MP triggers pyramid viewport mode by default


def _to_2d(arr: Any) -> Any:
    """Reduce leading singleton axes (T, C, Z) to a 2D (Y, X) slice lazily."""
    cur = arr
    while getattr(cur, "ndim", 0) > 2:
        cur = cur[0]
    return cur


class PyramidImageSource:
    """Lazy multi-resolution 2D image pyramid backed by OME-Zarr, pyramidal TIFF, or Dask arrays."""

    def __init__(self, levels: list[Any], *, source_path: Path | None = None, channels: bool = False) -> None:
        if not levels:
            raise ValueError("PyramidImageSource requires at least one resolution level")
        self.channels = bool(channels)  # levels are (C, Y, X); a tile is (C, h, w)
        self._levels = list(levels) if self.channels else [_to_2d(lvl) for lvl in levels]
        self.source_path = source_path
        h0, w0 = int(self._levels[0].shape[-2]), int(self._levels[0].shape[-1])
        self.base_shape: tuple[int, int] = (h0, w0)
        self.level_shapes: list[tuple[int, int]] = [(int(a.shape[-2]), int(a.shape[-1])) for a in self._levels]
        self.scales: list[float] = [
            max(w0 / max(w, 1), h0 / max(h, 1)) for (h, w) in self.level_shapes
        ]

    @property
    def n_levels(self) -> int:
        return len(self._levels)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self._levels[0].dtype)

    @property
    def total_pixels(self) -> int:
        return self.base_shape[0] * self.base_shape[1]

    @classmethod
    def from_ome_zarr(cls, path: str | Path) -> "PyramidImageSource":
        import zarr
        from vexel.readers.ome_zarr import _multiscale_meta

        p = Path(path)
        grp = zarr.open_group(str(p), mode="r")
        ms = _multiscale_meta(grp)
        datasets = ms.get("datasets") or []
        if datasets:
            arrays = [da.from_zarr(grp[str(ds["path"])]) for ds in datasets]
        else:
            arrays = [da.from_zarr(grp[k]) for k in sorted(grp.array_keys())]
        return cls(arrays, source_path=p)

    @classmethod
    def from_array(
        cls,
        data: np.ndarray | da.Array,
        *,
        min_side: int = 512,
        chunk_size: int = 512,
    ) -> "PyramidImageSource":
        """Build a lazy multi-level Dask pyramid in memory (zero eager copy of full array)."""
        arr2d = _to_2d(data)
        if isinstance(arr2d, da.Array):
            base = arr2d
        else:
            arr_np = np.asarray(arr2d)
            chunks = (min(arr_np.shape[0], chunk_size), min(arr_np.shape[1], chunk_size))
            base = da.from_array(arr_np, chunks=chunks)
        levels: list[Any] = [base]
        cur = base
        while max(cur.shape) > min_side and min(cur.shape) >= 2:
            h2 = (cur.shape[0] // 2) * 2
            w2 = (cur.shape[1] // 2) * 2
            if h2 < 2 or w2 < 2:
                break
            nxt = cur[:h2:2, :w2:2]
            levels.append(nxt)
            cur = nxt
        return cls(levels)

    @classmethod
    def from_planes(cls, data: np.ndarray, *, channels: bool = False, min_side: int = 512) -> "PyramidImageSource":
        """A pyramid over an array already in memory, without copying it: every level is a strided
        view (each second pixel of the level above), so building it costs nothing and a tile copies
        only its own pixels. ``channels``: ``data`` is ``(C, Y, X)``; otherwise ``(Y, X)``."""
        base = np.asarray(data)
        hh, ww = base.shape[-2], base.shape[-1]
        levels: list[Any] = [base]
        steps = [1]
        while max(hh // steps[-1], ww // steps[-1]) > min_side:
            step = steps[-1] * 2
            h, w = hh // step, ww // step
            if min(h, w) < 2:
                break
            levels.append(base[..., : h * step : step, : w * step : step])
            steps.append(step)
        src = cls(levels, channels=channels)
        src.scales = [float(k) for k in steps]  # level pixel i is base pixel i * step
        return src

    @classmethod
    def from_tiff(cls, path: str | Path, *, series: int = 0) -> "PyramidImageSource":
        import tifffile
        import zarr

        p = Path(path)
        with tifffile.TiffFile(p) as tf:
            s = tf.series[min(max(0, int(series)), len(tf.series) - 1)]
            if len(s.levels) > 1:
                store = s.aszarr()
                grp = zarr.open_group(store, mode="r")
                keys = sorted(grp.array_keys(), key=lambda k: int(k) if k.isdigit() else 999)
                arrays = [da.from_zarr(grp[k]) for k in keys]
                return cls(arrays, source_path=p)
            store = s.aszarr()
            arr = da.from_zarr(zarr.open_array(store, mode="r"))
            src = cls.from_array(arr)
            src.source_path = p
            return src

    def choose_level(self, view_scale: float) -> int:
        """Select the best pyramid level for the current QGraphicsView zoom scale.

        ``view_scale`` is screen-pixels per level-0 pixel (e.g. 0.25 = zoomed out 4x).
        """
        s = max(float(view_scale), 1e-6)
        needed_downsample = 1.0 / s
        best = 0
        for lvl, factor in enumerate(self.scales):
            if factor <= needed_downsample * 1.15:
                best = lvl
        return best

    def read_tile(self, level: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Lazily materialize a single ``(y0:y1, x0:x1)`` tile at ``level``."""
        lvl = min(max(0, int(level)), self.n_levels - 1)
        arr = self._levels[lvl]
        h, w = self.level_shapes[lvl]
        yy0, yy1 = max(0, int(y0)), min(h, int(y1))
        xx0, xx1 = max(0, int(x0)), min(w, int(x1))
        if yy1 <= yy0 or xx1 <= xx0:
            return np.zeros(arr.shape[:-2] + (0, 0), dtype=arr.dtype)
        return np.asarray(arr[..., yy0:yy1, xx0:xx1])

    def read_roi(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Materialize a full-resolution level-0 crop for exact quantitative ROI analysis."""
        return self.read_tile(0, y0, y1, x0, x1)

    def overview(self, max_side: int = 1024) -> np.ndarray:
        """Return a small overview plane suitable for fast histogram and initial display."""
        chosen = self.n_levels - 1
        for lvl, (h, w) in enumerate(self.level_shapes):
            if max(h, w) <= max_side:
                chosen = lvl
                break
        h, w = self.level_shapes[chosen]
        return self.read_tile(chosen, 0, h, 0, w)

    def level0_array(self) -> Any:
        return self._levels[0]


class MappedSource:
    """Tiles of ``base`` passed through ``fn`` (e.g. labels to an RGBA outline overlay), read with
    ``halo`` pixels around them so what ``fn`` sees at a tile's edge matches the whole picture; the
    result is cut back to the tile. Has the pyramid's levels, shapes and scales."""

    def __init__(self, base: PyramidImageSource, fn: Callable[[np.ndarray], np.ndarray], *, halo: int = 1) -> None:
        self.base = base
        self.fn = fn
        self.halo = max(0, int(halo))
        self.base_shape = base.base_shape
        self.level_shapes = base.level_shapes
        self.scales = base.scales
        self.n_levels = base.n_levels

    def choose_level(self, view_scale: float) -> int:
        return self.base.choose_level(view_scale)

    def read_tile(self, level: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        h, w = self.level_shapes[min(max(0, int(level)), self.n_levels - 1)]
        y0, y1, x0, x1 = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
        g = self.halo
        ya, xa = max(0, y0 - g), max(0, x0 - g)
        raw = self.base.read_tile(level, ya, min(h, y1 + g), xa, min(w, x1 + g))
        out = self.fn(raw)
        return out[y0 - ya : y0 - ya + (y1 - y0), x0 - xa : x0 - xa + (x1 - x0)]


def rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    """An RGB or RGBA uint8 ``(h, w, 3|4)`` array as a pixmap."""
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = a.shape[:2]
    if h == 0 or w == 0:
        return QPixmap()
    fmt, n = (QImage.Format.Format_RGBA8888, 4) if a.shape[2] == 4 else (QImage.Format.Format_RGB888, 3)
    return QPixmap.fromImage(QImage(a.data, w, h, n * w, fmt).copy())


def _array_to_pixmap(tile: np.ndarray, lut: tuple[float, float, float] | None = None) -> QPixmap:
    if tile.size == 0:
        return QPixmap()
    if tile.ndim == 3 and tile.dtype == np.uint8 and tile.shape[2] in (3, 4):
        return rgb_to_pixmap(tile)
    if lut is not None:
        lo, hi, gamma = lut
        u8 = np.clip(apply_window_lut(tile, lo, hi, gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    elif tile.dtype == np.uint8:
        u8 = np.ascontiguousarray(tile)
    else:
        f = tile.astype(np.float32, copy=False)
        lo_v, hi_v = float(np.nanmin(f)), float(np.nanmax(f))
        span = hi_v - lo_v if hi_v > lo_v else 1.0
        u8 = np.clip((f - lo_v) / span * 255.0, 0.0, 255.0).astype(np.uint8)
    u8 = np.ascontiguousarray(u8)
    h, w = u8.shape[:2]
    qimg = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(qimg.copy())


@dataclass
class PyramidRenderStats:
    active_level: int = 0
    cached_tiles: int = 0
    tiles_fetched: int = 0
    cache_hits: int = 0


class PyramidViewportController:
    """Streams visible pyramid tiles into a QGraphicsScene with bounded LRU memory.

    ``render(tile) -> QPixmap`` turns a read tile into a picture (default: grey through the LUT,
    or RGB/RGBA uint8 as it is). ``origin`` ``(x, y)``: where level-0 pixel (0, 0) sits in the
    scene. ``parent``: tiles become children of this item (its visibility, opacity and clip apply).
    ``set_scene_rect``: make the scene exactly the picture (off when several share a scene)."""

    def __init__(
        self,
        scene: QGraphicsScene,
        source: Any,
        *,
        tile_size: int = 512,
        max_tiles: int = 64,
        z_value: float = -100.0,
        render: Callable[[np.ndarray], QPixmap] | None = None,
        origin: tuple[float, float] = (0.0, 0.0),
        parent: QGraphicsItem | None = None,
        set_scene_rect: bool = True,
    ) -> None:
        self.scene = scene
        self.source = source
        self.tile_size = max(64, int(tile_size))
        self.max_tiles = max(4, int(max_tiles))
        self.z_value = float(z_value)
        self.render = render
        self.origin = (float(origin[0]), float(origin[1]))
        self.parent = parent
        self._lut: tuple[float, float, float] | None = None
        self._cache: OrderedDict[tuple[int, int, int], QGraphicsPixmapItem] = OrderedDict()
        self.stats = PyramidRenderStats()
        h0, w0 = source.base_shape
        if set_scene_rect:
            self.scene.setSceneRect(QRectF(self.origin[0], self.origin[1], float(w0), float(h0)))

    def set_lut(self, lo: float, hi: float, gamma: float = 1.0) -> None:
        self._lut = (float(lo), float(hi), float(gamma))
        self.clear_cache()

    def set_render(self, render: Callable[[np.ndarray], QPixmap] | None) -> None:
        """Colour the tiles another way (display ranges, eyes, opacity changed): every tile is
        drawn again at the next ``update_viewport``."""
        self.render = render
        self.clear_cache()

    def _pixmap(self, tile: np.ndarray) -> QPixmap:
        return self.render(tile) if self.render is not None else _array_to_pixmap(tile, self._lut)

    def clear_cache(self) -> None:
        for item in self._cache.values():
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self._cache.clear()
        self.stats.cached_tiles = 0

    def update_viewport(self, scene_rect: QRectF, view_scale: float) -> PyramidRenderStats:
        """Render all tiles intersecting ``scene_rect`` at the level matching ``view_scale``."""
        lvl = self.source.choose_level(view_scale)
        factor = self.source.scales[lvl]
        lh, lw = self.source.level_shapes[lvl]
        ts = self.tile_size
        ox, oy = self.origin

        x0 = max(0, int(math.floor((scene_rect.left() - ox) / factor)))
        y0 = max(0, int(math.floor((scene_rect.top() - oy) / factor)))
        x1 = min(lw, int(math.ceil((scene_rect.right() - ox) / factor)))
        y1 = min(lh, int(math.ceil((scene_rect.bottom() - oy) / factor)))

        visible_keys: set[tuple[int, int, int]] = set()
        if x1 > x0 and y1 > y0:
            tx0, tx1 = x0 // ts, (x1 - 1) // ts
            ty0, ty1 = y0 // ts, (y1 - 1) // ts
            for ty in range(ty0, ty1 + 1):
                for tx in range(tx0, tx1 + 1):
                    key = (lvl, ty, tx)
                    visible_keys.add(key)
                    if key in self._cache:
                        self._cache.move_to_end(key)
                        item = self._cache[key]
                        item.setVisible(True)
                        self.stats.cache_hits += 1
                    else:
                        py0, py1 = ty * ts, min((ty + 1) * ts, lh)
                        px0, px1 = tx * ts, min((tx + 1) * ts, lw)
                        tile = self.source.read_tile(lvl, py0, py1, px0, px1)
                        pm = self._pixmap(tile)
                        if self.parent is not None:
                            item = QGraphicsPixmapItem(pm, self.parent)
                        else:
                            item = self.scene.addPixmap(pm)
                        item.setZValue(self.z_value)
                        item.setScale(factor)
                        item.setPos(ox + px0 * factor, oy + py0 * factor)
                        self._cache[key] = item
                        self.stats.tiles_fetched += 1

        # Hide cached tiles from other pyramid levels so they never bleed through
        for key, item in list(self._cache.items()):
            if key not in visible_keys:
                item.setVisible(False)

        # Enforce LRU eviction budget
        while len(self._cache) > self.max_tiles:
            oldest_key, oldest_item = self._cache.popitem(last=False)
            if oldest_key in visible_keys:
                # Re-insert visible tile and stop evicting if viewport itself exceeds budget
                self._cache[oldest_key] = oldest_item
                break
            if oldest_item.scene() is self.scene:
                self.scene.removeItem(oldest_item)

        self.stats.active_level = lvl
        self.stats.cached_tiles = len(self._cache)
        return self.stats

    def sync_from_view(self, view: QGraphicsView) -> PyramidRenderStats:
        rect = view.mapToScene(view.viewport().rect()).boundingRect()
        scale = float(view.transform().m11())
        return self.update_viewport(rect, scale)


def run_tiled_pyramid_segmentation(
    source: PyramidImageSource,
    segment_tile_fn: Callable[[np.ndarray], np.ndarray],
    *,
    tile_size: int = 512,
    halo: int = 64,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Run out-of-core 2D tiled instance segmentation with Union-Find cross-halo merging."""
    from vexel.engine.tiled_runner import tiled_segment_2d

    if cancel_check is not None and cancel_check():
        return np.zeros(source.base_shape, dtype=np.int32)
    arr = source.level0_array()
    h, w = source.base_shape
    step = max(1, int(tile_size))
    n_tiles = math.ceil(h / step) * math.ceil(w / step)
    done = [0]

    def wrapped(tile: np.ndarray) -> np.ndarray:
        if cancel_check is not None and cancel_check():
            return np.zeros(tile.shape[:2], dtype=np.int32)
        out = segment_tile_fn(tile)
        done[0] += 1
        if progress_cb is not None:
            progress_cb(min(done[0], n_tiles), n_tiles)
        return out

    return tiled_segment_2d(arr, wrapped, tile_size=tile_size, overlap=halo)


__all__ = [
    "PYRAMID_PIXEL_THRESHOLD",
    "MappedSource",
    "PyramidImageSource",
    "PyramidRenderStats",
    "PyramidViewportController",
    "rgb_to_pixmap",
    "run_tiled_pyramid_segmentation",
]
