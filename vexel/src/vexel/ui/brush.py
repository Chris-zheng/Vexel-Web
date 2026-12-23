"""Brush training for droplets: paint a few strokes, see the segmentation they give, use it.

Since UI5 this happens in the droplet window itself, on ③ 分析 → 标注与训练 (it was a window of its
own). ``BrushSession`` is the part without widgets: two brushes (objects, background) and an eraser
paint on any frame; after every stroke the pixel classifier is re-trained from all strokes, and
``overlay`` gives the frame's object probability (blue) with the outlines it produces (red) and the
strokes. ``save`` writes the training file (patches around the strokes) next to the data.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from vexel.i18n import tr

CLASSES = ["液滴", "背景"]
OBJECT, BACKGROUND, ERASE = 1, 2, 0
COLORS = {OBJECT: (37, 99, 235), BACKGROUND: (234, 88, 12)}  # stroke colours per class


UNDO_STEPS = 50  # strokes 撤销 can take back


class BrushSession:
    """Strokes on the frames of one recording and the pixel classifier they train.

    ``frame(t)`` returns frame ``t`` of the channel painted on."""

    def __init__(self, frame: Callable[[int], np.ndarray], out_dir: str | Path) -> None:
        self._frame = frame
        self.out_dir = Path(out_dir)
        self.strokes: dict[int, np.ndarray] = {}
        self._undo: list[tuple[int, np.ndarray | None]] = []  # (frame, its strokes before the change)
        self._redo: list[tuple[int, np.ndarray | None]] = []
        self.images: dict[int, np.ndarray] = {}
        self.model: Any = None
        self.message = tr("先在一个液滴里画一笔，再在背景上画一笔。")

    def image(self, t: int) -> np.ndarray:
        if t not in self.images:
            self.images[t] = np.asarray(self._frame(t)).astype(np.float32)
        return self.images[t]

    # -- painting -------------------------------------------------------------------------------

    def paint(self, t: int, cls: int, y0: float, x0: float, y1: float, x1: float, size: float = 4) -> None:
        """A stroke segment of class ``cls`` (0 erases) on frame ``t``, ``size`` pixels wide."""
        from skimage.draw import disk

        img = self.image(t)
        s = self.strokes.setdefault(t, np.zeros(img.shape, np.uint8))
        r = max(size / 2, 0.6)
        n = max(1, int(np.hypot(y1 - y0, x1 - x0)))
        for k in range(n + 1):
            rr, cc = disk((y0 + (y1 - y0) * k / n, x0 + (x1 - x0) * k / n), r, shape=s.shape)
            s[rr, cc] = cls

    def begin(self, t: int) -> None:
        """A stroke (or a clear) on frame ``t`` starts: remember the frame's strokes for 撤销."""
        s = self.strokes.get(t)
        self._undo.append((t, None if s is None else s.copy()))
        del self._undo[:-UNDO_STEPS]
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> int | None:
        """Put back the last stroke's frame as it was; returns the frame (None: nothing to undo)."""
        return self._swap(self._undo, self._redo)

    def redo(self) -> int | None:
        return self._swap(self._redo, self._undo)

    def _swap(self, take: list[tuple[int, np.ndarray | None]], give: list[tuple[int, np.ndarray | None]]) -> int | None:
        if not take:
            return None
        t, before = take.pop()
        now = self.strokes.get(t)
        give.append((t, None if now is None else now.copy()))
        if before is None:
            self.strokes.pop(t, None)
        else:
            self.strokes[t] = before
        self.retrain()
        return t

    def stroke(self, t: int, cls: int, points: list[tuple[float, float]], size: float = 4) -> bool:
        """A polyline in image pixels, then re-training (tests, scripted demos)."""
        self.begin(t)
        for (y0, x0), (y1, x1) in zip(points, points[1:] or points):
            self.paint(t, cls, y0, x0, y1, x1, size)
        return self.retrain()

    def clear(self, t: int) -> None:
        s = self.strokes.get(t)
        if s is not None and (s > 0).any():
            self.begin(t)
        self.strokes.pop(t, None)
        self.retrain()

    def painted(self) -> list[int]:
        return sorted(t for t, s in self.strokes.items() if (s > 0).any())

    def counts(self) -> dict[int, int]:
        out = {OBJECT: 0, BACKGROUND: 0}
        for s in self.strokes.values():
            for c in out:
                out[c] += int((s == c).sum())
        return out

    # -- training and preview ---------------------------------------------------------------------

    def _arrays(self) -> dict[str, Any] | None:
        from vexel.ops.classify import PATCH_MARGIN

        painted = self.painted()
        if not painted:
            return None
        all_px = np.concatenate([self.image(t).ravel() for t in painted])
        lo, hi = np.percentile(all_px, (0.5, 99.5))
        arrays: dict[str, Any] = {"classes": np.array(CLASSES), "range": np.array([lo, max(hi, lo + 1)]), "frames": np.array(painted)}
        for t in painted:
            s = self.strokes[t]
            ys, xs = np.nonzero(s)
            y0, y1 = max(0, ys.min() - PATCH_MARGIN), min(s.shape[0], ys.max() + PATCH_MARGIN + 1)
            x0, x1 = max(0, xs.min() - PATCH_MARGIN), min(s.shape[1], xs.max() + PATCH_MARGIN + 1)
            arrays[f"image_{t}"] = self.image(t)[y0:y1, x0:x1]
            arrays[f"strokes_{t}"] = s[y0:y1, x0:x1]
        return arrays

    def retrain(self) -> bool:
        """Train the classifier on all strokes; ``message`` says what happened. True when trained."""
        from vexel.ops.classify import train

        arrays = self._arrays()
        c = self.counts()
        self.model = None
        if arrays is None or not (c[OBJECT] and c[BACKGROUND]):
            self.message = tr("液滴和背景都至少画一笔。")
            return False
        try:
            self.model = train(arrays=arrays)
        except ValueError as e:
            self.message = str(e)
            return False
        self.message = tr(f"已用 {len(arrays['frames'])} 帧上的 {c[OBJECT] + c[BACKGROUND]} 个像素训练。检查红线是否套准每个液滴；不对的地方补一笔。")
        return True

    def segment(self, t: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Object probability and labels of frame ``t`` with the current strokes (the same
        post-processing as the segment.pixel_classifier operator's defaults)."""
        from vexel.ops.classify import labels_from_probability

        if self.model is None:
            return None
        prob = self.model.probabilities(self.image(t))[..., 0]
        return prob, labels_from_probability(prob)

    def overlay(self, t: int, preview: bool = True) -> np.ndarray:
        """RGBA over frame ``t``: the probability tint and outlines (``preview``), then the strokes."""
        from skimage.segmentation import find_boundaries

        h, w = self.image(t).shape
        rgba = np.zeros((h, w, 4), np.uint8)
        if preview and (seg := self.segment(t)) is not None:
            prob, labels = seg
            rgba[..., :3] = (38, 102, 242)
            rgba[..., 3] = np.clip(prob * 115, 0, 255).astype(np.uint8)
            rgba[find_boundaries(labels, mode="outer")] = (255, 38, 38, 255)
        s = self.strokes.get(t)
        if s is not None:
            for cls, color in COLORS.items():
                rgba[s == cls] = (*color, 255)
        return rgba

    # -- the training file ----------------------------------------------------------------------------

    def save(self) -> tuple[str, str, int] | None:
        """Write the training file; returns (path, SHA-256, number of painted frames)."""
        from vexel.ops.classify import save_training

        if self.model is None:
            return None
        frames = {t: self.image(t) for t in self.painted()}
        path = self.out_dir / f"brush-{datetime.now():%Y%m%d-%H%M%S}.npz"
        sha = save_training(path, frames, {t: self.strokes[t] for t in frames}, CLASSES)
        return str(path), sha, len(frames)


__all__ = ["BACKGROUND", "CLASSES", "COLORS", "ERASE", "OBJECT", "BrushSession"]
