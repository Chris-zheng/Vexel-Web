"""The 候选 row of consensus selection, shared by the SEM and fluorescence windows
(docs/plan_segmentation_quality.md S1): a heading with its ⓘ, up to ``SHOWN`` thumbnails (the
image with each candidate's outlines; the first tagged 推荐), and a status line."""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from vexel.i18n import tr
from vexel.ui.info import with_info

SHOWN = 4  # thumbnails at most
THUMB = 112  # their width, pixels
COLUMNS = 2  # thumbnails a row: the step panel is about 390 px wide
CAPTION = THUMB + 48  # caption lines longer than this are elided (the whole name on hover)


def to_grey8(a: np.ndarray) -> np.ndarray:
    """A picture of any grey image: its 0.5-99.5 % levels to 0-255."""
    a = np.asarray(a, np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    lo, hi = np.percentile(a, [0.5, 99.5]) if a.size else (0.0, 1.0)
    return np.clip((a - lo) / max(float(hi - lo), 1e-6) * 255, 0, 255).astype(np.uint8)


def outline_thumbnail(grey: np.ndarray, labels: np.ndarray, width: int = THUMB, colour: tuple[int, int, int] = (255, 196, 0)) -> QPixmap:
    """``grey`` (uint8) with the outlines of ``labels``, ``width`` pixels wide."""
    from PIL import Image

    h, w = grey.shape[:2]
    tw, th = width, max(1, round(width * h / max(w, 1)))
    small = np.asarray(Image.fromarray(np.asarray(grey, np.uint8)).resize((tw * 2, th * 2), Image.BILINEAR))
    lab = np.asarray(Image.fromarray(np.asarray(labels, np.int32)).resize((tw * 2, th * 2), Image.NEAREST))
    edge = np.zeros(lab.shape, bool)
    edge[:-1] |= lab[:-1] != lab[1:]
    edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    rgb = np.stack([small] * 3, -1)
    rgb[edge] = colour
    img = Image.fromarray(rgb).resize((tw, th), Image.BILINEAR)
    q = QImage(img.tobytes(), tw, th, tw * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(q)


class CandidateRow(QWidget):
    """``picked(i)`` when the ``i``-th thumbnail is clicked."""

    picked = Signal(int)

    def __init__(self, title: str, info: str, parent: Any = None) -> None:
        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        head, self.info = with_info(QLabel(title), info)
        top.addWidget(head)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.status, 1)
        v.addLayout(top)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        self.buttons: list[QToolButton] = []
        for i in range(SHOWN):
            b = QToolButton()
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIconSize(QSize(THUMB, THUMB * 3 // 4))
            b.setCheckable(True)
            b.clicked.connect(lambda _c=False, i=i: self.picked.emit(i))
            b.hide()
            grid.addWidget(b, i // COLUMNS, i % COLUMNS)
            self.buttons.append(b)
        grid.setColumnStretch(COLUMNS, 1)
        v.addLayout(grid)

    def set_text(self, text: str) -> None:
        """Only a line (busy, failed, nothing found): no thumbnails."""
        for b in self.buttons:
            b.hide()
        self.status.setText(text)

    def set_candidates(self, items: list[tuple[QPixmap, str, str, bool]], status: str = "") -> None:
        """``items``: (thumbnail, caption, hover text, checked), best first; the first is tagged 推荐."""
        for i, b in enumerate(self.buttons):
            if i >= len(items):
                b.hide()
                continue
            pic, caption, tip, checked = items[i]
            b.setIcon(QIcon(pic))
            full = (tr("推荐") + " · " if i == 0 else "") + caption
            fm = b.fontMetrics()
            b.setText("\n".join(fm.elidedText(line, Qt.TextElideMode.ElideRight, CAPTION) for line in full.split("\n")))
            b.setToolTip(full.replace("\n", " · ") + "\n" + tip if b.text() != full else tip)
            b.setChecked(checked)
            b.show()
        self.status.setText(status)

    def shown(self) -> list[QToolButton]:
        return [b for b in self.buttons if not b.isHidden()]


def distinct(ranked: list[Any], key: str = "key") -> list[Any]:
    """The ranked candidates to show: found something, and not (nearly) the same as one shown
    before (``same_as``), at most ``SHOWN``."""
    out, seen = [], set()
    for c in ranked:
        k = getattr(c, key)
        if k in seen or c.score < 0:
            continue
        out.append(c)
        seen.update([k, *c.same_as])
        if len(out) == SHOWN:
            break
    return out


__all__ = ["SHOWN", "THUMB", "CandidateRow", "distinct", "outline_thumbnail", "to_grey8"]
