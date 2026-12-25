"""The droplet window's constants and small helpers: the four built-in recipes, the advanced
settings (shown in ③ 分析 → 高级设置), number formatting and why a recording cannot be opened.

Text here is written in Chinese and translated where it is shown (``tr``)."""

from __future__ import annotations

import math
from typing import Any

from qtpy.QtWidgets import QLineEdit

from vexel.engine import Recipe

RECIPE = "droplet_basic"
RECIPE_CELLS = "droplet_encapsulation"
RECIPE_FLUO = "droplet_fluorescence"
RECIPE_FLUO_CELLS = "droplet_fluorescence_encapsulation"
RECIPES = (RECIPE, RECIPE_CELLS, RECIPE_FLUO, RECIPE_FLUO_CELLS)
PREVIEW_FRAMES = 200
_TO_UM = {"um": 1.0, "nm": 1e-3, "mm": 1e3}
_UNIT_LABEL = {"um": "µm", "px": "px"}

# key, label, min, max, step, decimals, suffix, display scale, tooltip
ADVANCED: list[tuple[str, str, float, float, float, int, str, float, str]] = [
    ("seg.min_diameter_px", "最小液滴直径", 0, 10000, 1, 0, " px", 1, "“自动”按每帧液滴的典型大小设定查找范围。小卫星液滴被当成液滴时调高"),
    ("seg.max_diameter_px", "最大液滴直径", 0, 10000, 1, 0, " px", 1, "“自动”按每帧液滴的典型大小设定查找范围。大液滴漏检时调高"),
    ("seg.min_score", "轮廓完整度", 0.05, 1, 0.05, 2, "", 1, "圆周上至少有这一比例落在边缘上才算液滴。漏检时调低，凭空多出圆时调高"),
    ("seg.motion_threshold", "最低对比度", 0, 255, 1, 1, "", 1, "扣除背景后低于该灰度差的地方不找液滴边缘（会按噪声自动抬高）。漏检时调低，空白处误检时调高"),
    ("track.max_distance_px", "最大帧间位移", 1, 10000, 1, 1, " px", 1, "同一液滴相邻两帧的最大移动距离。同一液滴被数成多个时调高"),
    ("droplets.count_line", "计数线位置", 5, 95, 5, 0, " %", 100, "沿流动方向的计数线位置；液滴越过此线时计数一次"),
    ("inclusions.cell_diameter_px", "细胞直径", 1, 500, 0.5, 1, " px", 1, "单个细胞的典型直径。两个相邻细胞被数成一个时调小"),
    ("inclusions.min_contrast", "细胞最低对比度", 0, 65535, 1, 1, "", 1, "细胞与液滴内部的最小灰度差。“自动”按每帧估计的噪声设定；漏数时调低，空液滴被数出细胞时调高"),
    ("positivity.threshold", "阳性阈值", 0, 1e9, 1, 1, "", 1, "液滴荧光（扣除背景后的平均值）高于此值判为阳性。“自动”在能分出阴阳两群时自动定阈值；用阴性对照确定阈值后可在此固定"),
]
# ③ 分析's tiles: key, name, recipe (cells, fluorescence), what it measures; the fluorescence ones
# are a preview in 0.8 (shown with VEXEL_PREVIEW=1, or once a plan or a loaded setting chose one)
WORKFLOWS: list[tuple[str, str, tuple[bool, bool], str]] = [
    ("size", "液滴尺寸", (False, False), "每个液滴的直径、体积、圆度，生成频率和粒径 CV"),
    ("cells", "包裹计数", (True, False), "另数每个液滴里的细胞：空滴、单包裹、多包裹比例，并与泊松分布比较"),
    ("fluo", "阴阳性判读", (False, True), "测每个液滴的荧光，判为阳性或阴性，给出阳性比例、每滴平均拷贝数和浓度（预览）"),
    ("fluo_cells", "包裹 + 荧光", (True, True), "包裹计数和阴阳性判读一起做 · 预览"),
]
FLAG_SHORT = {
    "low_circularity": "形状不圆",
    "size_outlier": "粒径异常",
    "count_unstable": "计数不稳",
    "near_threshold": "近阈值",
    "few_frames": "帧数少",
}
AUTO_KEYS = {"seg.min_diameter_px", "seg.max_diameter_px", "inclusions.min_contrast", "positivity.threshold"}  # 0 on the spin box means "automatic"


def recipe_defaults(name: str = RECIPE) -> dict[str, Any]:
    """Every overridable setting of a built-in recipe: step parameters and channel numbers."""
    resolved = Recipe.load(name).resolve()
    out: dict[str, Any] = {f"{s.id}.{k}": v for s in resolved.steps for k, v in s.params.items()}
    out["input.channel"] = resolved.input.channel
    out.update({f"input.channels.{k}": v for k, v in resolved.input.channels.items()})
    return out


def parse_positive(text: str) -> float | None:
    text = text.strip().replace(",", ".")
    if not text:
        return None
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(text)
    return value


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and not math.isfinite(value):
        return "–"
    return f"{value:.{digits}g}"


def conc(value: float | None) -> str:
    """Concentrations span many orders of magnitude: thousands separators, 3 significant digits below 100."""
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def number_edit(placeholder: str) -> QLineEdit:
    from vexel.i18n import tr

    edit = QLineEdit()
    edit.setPlaceholderText(tr(placeholder))
    edit.setClearButtonEnabled(True)
    return edit


def open_error(e: Exception) -> str:
    """Why a recording cannot be opened, in words (not decoder error numbers or folder paths)."""
    import re

    text = str(e)
    if "Invalid data found" in text or "moov atom" in text or isinstance(e, EOFError):
        return "文件已损坏，或者不是视频（视频解码器读不出内容）。"
    if text.startswith("no reader for"):
        return "文件夹里没有可读的图像或视频（支持 TIFF / OME-TIFF、AVI / MP4 / MOV、图像序列）。"
    if isinstance(e, FileNotFoundError):
        return "文件不存在。"
    return re.sub(r"(?:[A-Za-z]:)?[\\/](?:[^\\/\s'\"]+[\\/])+", "", f"{type(e).__name__}: {text}")[:400]




_parse_positive, _fmt, _conc, _number_edit = parse_positive, fmt, conc, number_edit

_open_error = open_error  # (the name scripts used)

__all__ = ["ADVANCED", "AUTO_KEYS", "FLAG_SHORT", "PREVIEW_FRAMES", "RECIPE", "RECIPES", "RECIPE_CELLS", "RECIPE_FLUO",
           "RECIPE_FLUO_CELLS", "WORKFLOWS", "conc", "fmt", "number_edit", "open_error", "parse_positive", "recipe_defaults"]  # fmt: skip
