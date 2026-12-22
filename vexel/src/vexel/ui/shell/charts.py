"""图像 | 图表 above the image area, the same in every module (UI8, decision 2 of 12-21: the charts
go in the image area, the side panel is too narrow for them).

- ``PageBar``: the row of toggle buttons (图像 · 图表, and 复核 in the droplet window).
- ``ChartPage``: the 图表 page — a heading, one line on what is shown, a row of up to four
  summary cards (``set_cards``, as the droplet dashboard's), and the module's chart (SEM: the
  selected measurement's objects; 荧光: every cell; 液滴: its own dashboard).
- ``ChartsMixin`` (part of ``ShellMixin``): ``_shell_pages`` puts the bar and the pages around the
  image widget, ``show_page`` switches, ``set_charts_ready`` greys 图表 out with a tooltip saying
  what to do first, and 视图 gets 图像 (Ctrl+1) · 图表 (Ctrl+2).
"""

from __future__ import annotations

from qtpy.QtCore import Signal
from qtpy.QtGui import QAction
from qtpy.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from vexel.i18n import tr

PAGES = (("image", "图像", "Ctrl+1"), ("charts", "图表", "Ctrl+2"))


class PageBar(QWidget):
    """图像 | 图表 (| 复核): one checked at a time; ``chosen`` says which was clicked."""

    chosen = Signal(str)

    def __init__(self, items: list[tuple[str, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 6, 8, 6)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, tip in items:
            b = QPushButton(tr(text))
            b.setObjectName("toggle")
            b.setCheckable(True)
            b.setToolTip(tr(tip))
            b.clicked.connect(lambda _c=False, k=key: self.chosen.emit(k))
            row.addWidget(b)
            self.buttons[key] = b
        row.addStretch(1)

    def set_current(self, key: str) -> None:
        for k, b in self.buttons.items():
            b.setChecked(k == key)


class ChartPage(QWidget):
    """The 图表 page: heading, one line on what is shown, the chart; a note while there is none."""

    def __init__(self, chart: QWidget, empty: str, parent: QWidget | None = None) -> None:
        from vexel.ui.widgets import heading, muted

        super().__init__(parent)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 16, 24, 16)
        v.setSpacing(8)
        self.heading = heading(tr("分布"))
        v.addWidget(self.heading)
        self.info = muted("")
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        self.cards_row = QWidget()  # up to four summary cards (set_cards)
        cr = QHBoxLayout(self.cards_row)
        cr.setContentsMargins(0, 4, 0, 4)
        cr.setSpacing(10)
        self.cards = []
        v.addWidget(self.cards_row)
        self.cards_row.hide()
        self.chart = chart
        v.addWidget(chart, 1)
        self.empty = QLabel(tr(empty))
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        v.addWidget(self.empty)
        v.addStretch(0)

    def set_info(self, title: str, info: str) -> None:
        self.heading.setText(title)
        self.info.setText(info)

    def set_cards(self, items: list[tuple[str, str, str]]) -> None:
        """The summary cards above the chart: (title, value, detail), at most four; none hides the row."""
        from vexel.ui.widgets import Card

        items = list(items)[:4]
        lay = self.cards_row.layout()
        while len(self.cards) < len(items):
            card = Card("")
            lay.addWidget(card, 1)
            self.cards.append(card)
        for i, card in enumerate(self.cards):
            card.setVisible(i < len(items))
            if i < len(items):
                title, value, detail = items[i]
                card.title.setText(title)
                card.set(value, detail)
        self.cards_row.setVisible(bool(items))


class ChartsMixin:
    """图像 | 图表 for a module window (needs ``view_menu``-style menus built by the window)."""

    def _shell_pages(self, image: QWidget, chart: QWidget, *, empty: str, image_tip: str, chart_tip: str) -> QWidget:
        """The image area's column: the bar on top, then 图像 (``image``) or 图表 (``chart`` on a ``ChartPage``)."""
        col = QWidget()
        v = QVBoxLayout(col)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.page_bar = PageBar([("image", "图像", image_tip), ("charts", "图表", chart_tip)])
        self.page_bar.chosen.connect(self.show_page)
        v.addWidget(self.page_bar)
        self.pages = QStackedWidget()
        self.pages.addWidget(image)
        self.chart_page = ChartPage(chart, empty)
        self.pages.addWidget(self.chart_page)
        v.addWidget(self.pages, 1)
        self._charts_ready = False
        self.page_bar.set_current("image")
        self.set_charts_ready(False)
        return col

    def _shell_page_actions(self, menu: QMenu) -> None:
        """视图 → 图像 (Ctrl+1) · 图表 (Ctrl+2), as in the droplet window."""
        menu.addSeparator()
        self.page_acts: dict[str, QAction] = {}
        for key, text, keys in PAGES:
            act = menu.addAction(tr(text))
            act.setShortcut(keys)
            act.triggered.connect(lambda _c=False, k=key: self.show_page(k))
            self.page_acts[key] = act
        self.page_acts["charts"].setEnabled(getattr(self, "_charts_ready", False))

    def current_page(self) -> str:
        return "charts" if getattr(self, "pages", None) is not None and self.pages.currentIndex() == 1 else "image"

    def show_page(self, key: str) -> None:
        """图像 or 图表 (only once there is something to chart); the module fills the chart in ``fill_charts``."""
        if key == "charts" and self._charts_ready:
            self.fill_charts()
            self.pages.setCurrentIndex(1)
        else:
            self.pages.setCurrentIndex(0)
        self.page_bar.set_current(self.current_page())

    def set_charts_ready(self, ready: bool, why: str = "先运行一次分析，再看图表") -> None:
        """Enable 图表 when there are results; greyed out, its tooltip says what to do first. On the
        图表 page with no results any more, back to 图像; still results, the chart is drawn again."""
        self._charts_ready = bool(ready)
        b = self.page_bar.buttons["charts"]
        b.setEnabled(self._charts_ready)
        b.setToolTip(tr("对象的分布：直方图或两个量的散点图") if ready else tr(why))
        if hasattr(self, "page_acts"):
            self.page_acts["charts"].setEnabled(getattr(self, "_charts_ready", False))
        if self.current_page() == "charts":
            self.show_page("charts" if ready else "image")

    def fill_charts(self) -> None:
        """The module draws its chart for the current results (called as 图表 opens)."""


__all__ = ["PAGES", "ChartPage", "ChartsMixin", "PageBar"]
