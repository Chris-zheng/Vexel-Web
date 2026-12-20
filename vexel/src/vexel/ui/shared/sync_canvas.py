"""Multi-view synchronized zoom and pan controller (Sync Views) for QGraphicsView canvases."""

from __future__ import annotations

from typing import Any


class CanvasSyncGroup:
    """Keep zoom transform and pan scrollbars synchronized across 2+ QGraphicsView widgets."""

    def __init__(self, enabled: bool = True) -> None:
        self._views: list[Any] = []
        self._guard = False
        self.enabled = enabled

    def add(self, view: Any) -> None:
        if view in self._views:
            return
        self._views.append(view)
        view.horizontalScrollBar().valueChanged.connect(lambda _v, src=view: self.sync_from(src))
        view.verticalScrollBar().valueChanged.connect(lambda _v, src=view: self.sync_from(src))

    def remove(self, view: Any) -> None:
        if view in self._views:
            self._views.remove(view)

    def sync_from(self, source: Any) -> None:
        """Copy zoom transform and normalized scroll position from ``source`` to peer views."""
        if not self.enabled or self._guard or source not in self._views:
            return
        self._guard = True
        try:
            transform = source.transform()
            hs = source.horizontalScrollBar()
            vs = source.verticalScrollBar()
            h_span = max(1, hs.maximum() - hs.minimum())
            v_span = max(1, vs.maximum() - vs.minimum())
            h_frac = (hs.value() - hs.minimum()) / h_span
            v_frac = (vs.value() - vs.minimum()) / v_span
            for peer in self._views:
                if peer is source:
                    continue
                peer.setTransform(transform)
                ph = peer.horizontalScrollBar()
                pv = peer.verticalScrollBar()
                ph.setValue(int(round(ph.minimum() + h_frac * (ph.maximum() - ph.minimum()))))
                pv.setValue(int(round(pv.minimum() + v_frac * (pv.maximum() - pv.minimum()))))
        finally:
            self._guard = False
