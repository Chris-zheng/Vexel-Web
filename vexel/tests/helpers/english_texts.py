"""Every text a window shows, for the English-interface checks: widget texts and tooltips, combo
items, table cells, tab names, ⓘ explanations, toolbar actions, and every menu with its submenus
(最近打开, 外观, …). Shared by ``sem_english_ui.py``, ``fluo_english_ui.py`` and
``droplet_english_ui.py`` (UI6)."""

from __future__ import annotations

from qtpy.QtWidgets import QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QListWidget, QMenu, QTableWidget, QTabWidget, QToolBar, QWidget


def _menu(menu: QMenu) -> list[str]:
    out = [menu.title()]
    try:
        menu.aboutToShow.emit()  # menus filled when opened (最近打开)
    except RuntimeError:
        pass
    for a in menu.actions():
        out += [a.text(), a.toolTip(), a.statusTip()]
        if a.menu() is not None and a.menu() is not menu:
            out += _menu(a.menu())
    return out


def texts(root: QWidget) -> list[str]:
    out = [root.windowTitle()]
    for w in root.findChildren(QWidget):
        out += [w.toolTip(), w.accessibleDescription()]
        if isinstance(w, QLabel):
            out.append(w.text())
        elif isinstance(w, QAbstractButton):
            out.append(w.text())
            if hasattr(w, "info_text"):  # ⓘ
                out.append(w.info_text())
        elif isinstance(w, QGroupBox):
            out.append(w.title())
        elif isinstance(w, QComboBox):
            out += [w.itemText(i) for i in range(w.count())] + [str(w.itemData(i, 3) or "") for i in range(w.count())]
        elif isinstance(w, QLineEdit):
            out += [w.placeholderText(), w.text()]
        elif isinstance(w, QListWidget):
            out += [w.item(i).text() for i in range(w.count())] + [w.item(i).toolTip() for i in range(w.count())]
        elif isinstance(w, QTableWidget):
            out += [w.horizontalHeaderItem(c).text() for c in range(w.columnCount()) if w.horizontalHeaderItem(c)]
            out += [w.item(r, c).text() for r in range(w.rowCount()) for c in range(w.columnCount()) if w.item(r, c)]
        elif isinstance(w, QTabWidget):
            out += [w.tabText(i) for i in range(w.count())]
        elif isinstance(w, QToolBar):
            out += [a.text() for a in w.actions()] + [a.toolTip() for a in w.actions()]
        if hasattr(w, "suffix") and callable(w.suffix):
            out.append(w.suffix())
    if hasattr(root, "menuBar"):
        for m in root.menuBar().actions():
            out.append(m.text())
            if m.menu() is not None:
                out += _menu(m.menu())
    if hasattr(root, "statusBar"):
        out.append(root.statusBar().currentMessage())
    return out
