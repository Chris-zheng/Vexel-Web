"""Settings forms for preprocessing steps, built from their descriptions
(``vexel.ops.prep.catalog.Op`` / ``Param``).

Every module's preprocessing page uses this, so a step's settings look and behave the same
wherever they are edited: a choice is a drop-down, a yes/no a check box, a number a spin box
with its unit inside the box, and the help is the tooltip. Hidden settings (an implementation
version) are kept in the step, never shown.

    form = PrepForm(QFormLayout(box), on_change=timer.start)
    form.show(op, op.resolve(step.params))
    ...
    params = form.values()

A page that puts several settings on one row (fluorescence ② 预处理: method and strength side
by side) makes the inputs with :meth:`PrepForm.inputs`, lays them out itself, and writes saved
values back with :meth:`PrepForm.set_values`.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from qtpy.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QSpinBox

from vexel.i18n import tr

UNITS = {"像素": " 像素", "px": " px", "行": " 行", "lines": " lines", "倍": " ×", "times": " ×",
         "标准差": " SD", "standard deviations": " SD", "次": " 次", "iterations": " iterations"}  # fmt: skip
_UNIT_RE = re.compile(r"^(.*?)\s*[（(]([^（）()]+)[）)]$")


def param_label(prm: Any) -> tuple[str, str]:
    """A parameter's label in the interface language and its unit for inside the box: "最小直径
    （像素）" gives ("最小直径", " 像素"); labels without a plain unit come back whole."""
    text = tr(prm.label)
    m = _UNIT_RE.match(text)
    if m and prm.kind in ("int", "float") and m.group(2).strip() in UNITS:
        return m.group(1), UNITS[m.group(2).strip()]
    return text, ""


def decimals(prm: Any) -> int:
    """Decimals a number box shows for a setting's step size."""
    return 3 if prm.step < 0.1 else 2 if prm.step < 1 else 1


def make_input(prm: Any, value: Any, on_change: Callable[[], None] | None = None) -> Any:
    """The input for one setting (choice, bool, int or float), set to ``value``."""
    if prm.kind == "choice":
        w: Any = QComboBox()
        for v, label in prm.choices:
            w.addItem(tr(label), v)
        w.setCurrentIndex(max(0, [c[0] for c in prm.choices].index(value)))
        signal = w.currentIndexChanged
    elif prm.kind == "bool":
        w = QCheckBox()
        w.setChecked(bool(value))
        signal = w.toggled
    elif prm.kind == "int":
        w = QSpinBox()
        w.setRange(int(prm.lo), int(min(prm.hi, 2**31 - 1)))
        w.setValue(int(value))
        signal = w.valueChanged
    else:
        w = QDoubleSpinBox()
        w.setDecimals(decimals(prm))
        w.setRange(prm.lo, prm.hi)
        w.setSingleStep(prm.step)
        w.setValue(float(value))
        signal = w.valueChanged
    if on_change is not None:
        signal.connect(lambda *_a: on_change())
    unit = param_label(prm)[1]
    if unit:
        w.setSuffix(unit)
    if tr(prm.help):
        w.setToolTip(tr(prm.help))
    return w


def set_input(prm: Any, w: Any, value: Any) -> None:
    """Set an input made by :func:`make_input` to ``value``; an unknown choice selects the first."""
    if prm.kind == "choice":
        w.setCurrentIndex(max(0, w.findData(value)))
    elif prm.kind == "bool":
        w.setChecked(bool(value))
    elif prm.kind == "int":
        w.setValue(int(value))
    else:
        w.setValue(float(value))


def input_value(prm: Any, w: Any) -> Any:
    """The value an input made by :func:`make_input` holds."""
    if prm.kind == "choice":
        return w.currentData()
    if prm.kind == "bool":
        return w.isChecked()
    return w.value()


class PrepForm:
    """The settings of one step in a ``QFormLayout``: one labelled row per visible setting.

    ``widgets`` maps a setting's name to (its ``Param``, its input); ``on_change`` runs on
    every edit (typically a short timer that then applies :meth:`values`). Without a layout
    the form only makes the inputs (:meth:`inputs`) and the page places them."""

    def __init__(self, layout: QFormLayout | None = None, on_change: Callable[[], None] | None = None) -> None:
        self.layout = layout
        self.on_change = on_change
        self.widgets: dict[str, tuple[Any, Any]] = {}

    def clear(self) -> dict[str, tuple[Any, Any]]:
        while self.layout is not None and self.layout.rowCount():
            self.layout.removeRow(0)
        self.widgets = {}
        return self.widgets

    def show(self, op: Any, values: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
        """Rows for ``op``'s visible settings, set to ``values`` (all of them: ``op.resolve``)."""
        self.clear()
        for prm in op.params:
            if prm.hidden:
                continue  # kept in the step's settings, not edited here
            w = make_input(prm, values[prm.name], self.on_change)
            self.widgets[prm.name] = (prm, w)
            self.layout.addRow(param_label(prm)[0], w)
        return self.widgets

    def inputs(self, op: Any, values: dict[str, Any] | None = None) -> dict[str, tuple[Any, Any]]:
        """Inputs for ``op``'s visible settings, set to ``values`` (default: ``op.defaults()``),
        without adding rows: for a page that lays them out itself."""
        values = op.defaults() if values is None else values
        self.widgets = {}
        for prm in op.visible():
            self.widgets[prm.name] = (prm, make_input(prm, values[prm.name], self.on_change))
        return self.widgets

    def set_values(self, values: dict[str, Any]) -> None:
        """Set the inputs to ``values`` (settings without an input here are ignored)."""
        for name, v in values.items():
            if name in self.widgets:
                set_input(*self.widgets[name], v)

    def values(self) -> dict[str, Any]:
        """The settings as the inputs hold them now (hidden ones left out)."""
        return {name: input_value(prm, w) for name, (prm, w) in self.widgets.items()}


__all__ = ["PrepForm", "UNITS", "decimals", "input_value", "make_input", "param_label", "set_input"]
