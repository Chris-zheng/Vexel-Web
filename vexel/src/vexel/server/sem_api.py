"""SEM measurements over HTTP, for the web workbench: the browser sends the image it shows (its
pixels, or the original file so the instrument metadata and data bar can calibrate it) and
gets the validated Python measurement back - numbers, units, warnings and the outlines to draw.

- ``GET  /api/v1/sem/recipes?lang=zh|en``: every SEM measurement with its settings (names,
  kinds, choices, ranges, defaults), from the same definitions the SEM window uses.
- ``POST /api/v1/sem/measure``: one measurement of one image (see ``MeasureRequest``).

Images are held in memory or a temporary file for the request and deleted after it; nothing
is kept and nothing leaves this computer.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from vexel import __version__

MAX_BYTES = 96 * 1024 * 1024  # one request's image
UNITS = {"m": 1.0, "mm": 1e-3, "µm": 1e-6, "um": 1e-6, "nm": 1e-9, "pm": 1e-12, "px": None}


class ProcessingStepPayload(BaseModel):
    op: str
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class MeasureRequest(BaseModel):
    recipe: str
    params: dict[str, Any] = Field(default_factory=dict)
    processing_steps: list[ProcessingStepPayload] = Field(default_factory=list)
    region: list[float] | None = None  # [x0, y0, x1, y1] image pixels
    # the image: either the pixels the browser shows (grey, float32 little-endian, row-major)...
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    # ...or the original file (TIFF keeps the instrument metadata and data bar for calibration)
    file: str | None = None
    filename: str = "image.tif"
    pixel_size: float | None = None  # in ``unit`` per pixel; given: used as is (a calibration the person set)
    unit: str = "nm"
    crop_rows: int | None = None  # rows of the micrograph above the data bar
    lang: str = "zh"


class ProcessRequest(BaseModel):
    steps: list[ProcessingStepPayload] = Field(default_factory=list)
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    file: str | None = None
    filename: str = "image.tif"
    crop_rows: int | None = None
    lang: str = "zh"


class CalibrateRequest(BaseModel):
    file: str
    filename: str = "image.tif"
    use_ocr: bool = True
    use_metadata: bool = True
    lang: str = "zh"


class EncapsulinRequest(BaseModel):
    pixels: str | None = None
    width: int | None = None
    height: int | None = None
    file: str | None = None
    filename: str = "encapsulin.png"
    region: list[float] | None = None
    pixel_size: float | None = None
    unit: str = "nm"
    crop_rows: int | None = None
    sphere_diameter: float = 0.0
    sphere_sensitivity: float = 0.5
    min_diameter: float = 20.0
    detect_cargo: bool = True
    cargo_z_threshold: float = 1.2
    lang: str = "zh"


def _decode(text: str) -> bytes:
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError("the image is not valid base64") from e
    if len(raw) > MAX_BYTES:
        raise ValueError(f"the image is larger than {MAX_BYTES // 2**20} MB")
    return raw


def _unit_for(px: float | None, cols: int) -> tuple[str, float]:
    if not px:
        return "px", 1.0
    field = px * max(cols, 1)
    for unit, f in (("nm", 1e-9), ("µm", 1e-6), ("mm", 1e-3)):
        if field < f * 1e4:
            return unit, f
    return "mm", 1e-3


def _build_processing(steps_payload: list[ProcessingStepPayload]) -> Any:
    from vexel.packs.sem import process

    steps = []
    for item in steps_payload:
        if item.op not in process.OPS:
            raise ValueError(f"unknown SEM processing op {item.op!r}; known: {', '.join(process.OPS)}")
        steps.append(process.Step(op=item.op, params=dict(item.params), enabled=bool(item.enabled)))
    return process.Processing(steps=steps)


def _load_request_image(
    *,
    file_b64: str | None,
    filename: str,
    pixels_b64: str | None,
    width: int | None,
    height: int | None,
    want_calibration: bool = False,
) -> tuple[np.ndarray, Any]:
    from vexel.packs.sem import calibrate as semcal

    cal = None
    if file_b64:
        raw = _decode(file_b64)
        suffix = Path(filename).suffix.lower() if Path(filename).suffix else ".tif"
        if suffix not in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".dm3", ".dm4"):
            suffix = ".tif"
        with tempfile.TemporaryDirectory(prefix="vexel-sem-") as d:
            path = Path(d) / f"image{suffix}"
            path.write_bytes(raw)
            image = semcal.load_image(path)
            if want_calibration:
                cal = semcal.calibrate(path)
        return image, cal
    if pixels_b64 and width and height:
        raw = _decode(pixels_b64)
        n = int(width) * int(height)
        if n <= 0:
            raise ValueError("width and height must be positive integers")
        if len(raw) != 4 * n:
            raise ValueError(f"expected {n} float32 pixels ({4 * n} bytes), got {len(raw)} bytes")
        if n > semcal.MAX_PIXELS:
            raise ValueError(f"the image has {n / 1e6:.0f} MP, over the limit of {semcal.MAX_PIXELS / 1e6:.0f} MP")
        image = np.frombuffer(raw, dtype="<f4").reshape(int(height), int(width)).astype(np.float64)
        return image, None
    raise ValueError("send the image: 'pixels' with 'width' and 'height', or 'file'")


def ops(lang: str = "zh") -> list[dict[str, Any]]:
    from vexel.i18n import tr_in
    from vexel.packs.sem.process import OPS

    out = []
    for name, op in OPS.items():
        params = []
        for p in op.params:
            d: dict[str, Any] = {
                "name": p.name,
                "label": tr_in(p.label, lang),
                "kind": p.kind,
                "default": p.default,
                "help": tr_in(p.help, lang),
            }
            if p.kind == "choice":
                d["choices"] = [{"value": v, "label": tr_in(lab, lang)} for v, lab in p.choices]
            elif p.kind in ("int", "float"):
                d.update(min=p.lo, max=p.hi, step=p.step)
            params.append(d)
        out.append(
            {
                "name": name,
                "label": tr_in(op.label, lang),
                "role": op.role,
                "help": tr_in(op.help, lang),
                "params": params,
            }
        )
    return out


def recipes(lang: str = "zh") -> list[dict[str, Any]]:
    from vexel.i18n import tr_in
    from vexel.packs.sem.analysis import RECIPES

    out = []
    for rec in RECIPES.values():
        params = []
        for p in rec.params:
            d: dict[str, Any] = {"name": p.name, "label": tr_in(p.label, lang), "kind": p.kind, "default": p.default, "help": tr_in(p.help, lang)}
            if p.kind == "choice":
                d["choices"] = [{"value": v, "label": tr_in(lab, lang)} for v, lab in p.choices]
            elif p.kind in ("int", "float"):
                d.update(min=p.lo, max=p.hi, step=p.step)
            params.append(d)
        out.append({"name": rec.name, "label": tr_in(rec.label, lang), "help": tr_in(rec.help, lang), "params": params})
    return out


def process_image(req: ProcessRequest) -> dict[str, Any]:
    """Run the validated Python SEM preprocessing chain and return a PNG preview plus noise stats."""
    from PIL import Image

    from vexel.i18n import tr_in
    from vexel.packs.sem import process

    lang = "en" if req.lang == "en" else "zh"
    image, _ = _load_request_image(
        file_b64=req.file,
        filename=req.filename,
        pixels_b64=req.pixels,
        width=req.width,
        height=req.height,
        want_calibration=False,
    )
    proc_spec = _build_processing(req.steps)
    res = process.Processor(image, req.crop_rows).run(proc_spec)
    crop = req.crop_rows or None
    before = np.asarray(image[:crop] if crop else image, np.float64)
    after = res.analysis[:crop] if crop else res.analysis
    buf = io.BytesIO()
    Image.fromarray(res.display).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "engine": "vexel-python",
        "version": __version__,
        "width": int(res.display.shape[1]),
        "height": int(res.display.shape[0]),
        "display_png": f"data:image/png;base64,{png_b64}",
        "steps": [tr_in(s, lang) for s in process.describe(proc_spec)],
        "noise_before": float(process.noise_sigma(before)),
        "noise_after": float(process.noise_sigma(after)),
        "saturation": res.saturation,
        "notes": [tr_in(n, lang) for n in res.notes],
    }


def measure(req: MeasureRequest) -> dict[str, Any]:
    """One SEM measurement, as the SEM window makes it: optional preprocessing steps, the recipe's
    settings, and the pixel size from the person, the file's metadata, or its data bar."""
    from vexel.i18n import tr_in
    from vexel.packs.sem import process
    from vexel.packs.sem.analysis import RECIPES, AnalysisSpec, objects_table, run
    from vexel.packs.sem.measure import Scale, scale_from

    if req.recipe not in RECIPES:
        raise ValueError(f"unknown SEM measurement {req.recipe!r}; known: {', '.join(RECIPES)}")
    lang = "en" if req.lang == "en" else "zh"
    image, cal = _load_request_image(
        file_b64=req.file,
        filename=req.filename,
        pixels_b64=req.pixels,
        width=req.width,
        height=req.height,
        want_calibration=req.pixel_size is None,
    )

    crop_rows = req.crop_rows
    if req.pixel_size is not None:
        factor = UNITS.get(req.unit)
        scale = Scale(pixel_size=req.pixel_size * factor, source="manual", confirmed=True) if factor else Scale()
        calibration = {"source": "person", "confirmed": True, "text": f"{req.pixel_size:g} {req.unit}/px"}
    elif cal is not None and cal.ok:
        scale = scale_from(cal, 0.0)
        crop_rows = crop_rows or cal.crop_rows
        calibration = {"source": cal.source, "confirmed": bool(cal.confirmed), "text": tr_in(cal.describe(), lang),
                       "warnings": [tr_in(w, lang) for w in cal.warnings]}  # fmt: skip
    else:
        scale = Scale()
        calibration = {"source": "none", "confirmed": False, "text": tr_in("未标定：长度以像素为单位", lang)}

    proc_spec = _build_processing(req.processing_steps)
    res = process.Processor(image, crop_rows).run(proc_spec)
    spec = AnalysisSpec(id=1, recipe=req.recipe, region=req.region, params=dict(req.params))
    an = run(spec, res.analysis, scale, res.mask, crop_rows)
    unit, f = _unit_for(scale.pixel_size, image.shape[1])
    summary = []
    for key, label, v, kind in an.summary:
        if kind == "length" and v is not None and scale.pixel_size:
            v, u = v / f, unit
        elif kind == "length":
            u = "px"
        elif kind == "area" and v is not None and scale.pixel_size:
            v, u = v / f**2, f"{unit}²"
        else:
            u = "°" if kind == "angle" else ""
        summary.append({"key": key, "label": tr_in(label, lang), "value": tr_in(v, lang) if isinstance(v, str) else v, "unit": u, "kind": kind})
    table = objects_table([an], unit, f) if not an.error else None
    objects = [] if table is None or table.empty else table.drop(columns=["analysis", "recipe"], errors="ignore").head(1000).to_dict("records")
    shapes = [{"kind": k, "points": g if k != "ellipse" else list(g), "color": c, "anchor": list(a), "label": lab} for k, g, c, a, lab in an.shapes]
    digest = hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()
    return {"engine": "vexel-python", "version": __version__, "validated": True, "recipe": req.recipe,
            "recipe_label": tr_in(RECIPES[req.recipe].label, lang), "calibration": calibration, "unit": unit if scale.pixel_size else "px",
            "summary": summary, "objects": objects, "shapes": shapes, "warnings": [tr_in(w, lang) for w in an.warnings],
            "error": tr_in(an.error, lang) if an.error else None, "region": an.extra.get("region"), "crop_rows": crop_rows,
            "processing_steps": [tr_in(s, lang) for s in process.describe(proc_spec)],
            "image": {"width": int(image.shape[1]), "height": int(image.shape[0]), "sha256": digest},
            "settings": RECIPES[req.recipe].resolve(dict(req.params))}  # fmt: skip


def calibrate_image(req: CalibrateRequest) -> dict[str, Any]:
    """Run Zeiss/FEI/TESCAN metadata & databar OCR calibration on an uploaded SEM file."""
    from vexel.i18n import tr_in
    from vexel.packs.sem import calibrate as semcal

    lang = "en" if req.lang == "en" else "zh"
    raw = _decode(req.file)
    suffix = Path(req.filename).suffix.lower() if Path(req.filename).suffix else ".tif"
    if suffix not in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".dm3", ".dm4"):
        suffix = ".tif"
    with tempfile.TemporaryDirectory(prefix="vexel-sem-cal-") as d:
        path = Path(d) / f"image{suffix}"
        path.write_bytes(raw)
        cal = semcal.calibrate(path, use_ocr=req.use_ocr, use_metadata=req.use_metadata)
    unit, factor = _unit_for(cal.pixel_size, cal.image_shape[1] if cal.image_shape else 1024)
    return {
        "engine": "vexel-python",
        "version": __version__,
        "ok": bool(cal.ok),
        "confirmed": bool(cal.confirmed),
        "source": cal.source,
        "pixel_size_m": cal.pixel_size,
        "pixel_size": round(cal.pixel_size / factor, 6) if cal.pixel_size else None,
        "unit": unit if cal.pixel_size else "px",
        "crop_rows": cal.crop_rows,
        "crop_source": cal.crop_source,
        "label": cal.label,
        "scale_bar": cal.scale_bar,
        "image_shape": list(cal.image_shape) if cal.image_shape else None,
        "text": tr_in(cal.describe(), lang),
        "warnings": [tr_in(w, lang) for w in cal.warnings],
    }


def encapsulin_measure(req: EncapsulinRequest) -> dict[str, Any]:
    """Concentric-ring protein cage (encapsulin) segmentation + optional inner dark-cargo quantification."""
    mreq = MeasureRequest(
        recipe="particles",
        params={
            "separation": "spheres",
            "sphere_diameter": float(req.sphere_diameter),
            "sphere_sensitivity": float(req.sphere_sensitivity),
            "min_diameter": float(req.min_diameter),
            "smooth": 0.0,
        },
        region=req.region,
        pixels=req.pixels,
        width=req.width,
        height=req.height,
        file=req.file,
        filename=req.filename,
        pixel_size=req.pixel_size,
        unit=req.unit,
        crop_rows=req.crop_rows,
        lang=req.lang,
    )
    out = measure(mreq)
    out["recipe"] = "encapsulin"

    if req.detect_cargo and out.get("objects") and out.get("shapes"):
        image, _ = _load_request_image(
            file_b64=req.file,
            filename=req.filename,
            pixels_b64=req.pixels,
            width=req.width,
            height=req.height,
            want_calibration=False,
        )
        work = image[: req.crop_rows] if req.crop_rows else image
        h, w = work.shape[:2]
        g = np.asarray(work, dtype=np.float32)
        loaded_count = 0
        for obj, shp in zip(out["objects"], out["shapes"]):
            pts = shp.get("points") if isinstance(shp, dict) else None
            if not pts or len(pts) < 3:
                continue
            arr = np.asarray(pts, dtype=np.float32)
            cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            rad = float(np.median(np.hypot(arr[:, 0] - cx, arr[:, 1] - cy)))
            if rad < 4.0:
                continue
            y0, y1 = max(0, int(cy - rad)), min(h, int(cy + rad) + 1)
            x0, x1 = max(0, int(cx - rad)), min(w, int(cx + rad) + 1)
            patch = g[y0:y1, x0:x1]
            if patch.size < 9:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            dist = np.hypot(xx - cx, yy - cy)
            inner = patch[dist <= rad * 0.62]
            shell = patch[(dist >= rad * 0.68) & (dist <= rad * 0.96)]
            if inner.size < 6 or shell.size < 6:
                continue
            shell_med = float(np.median(shell))
            inner_med = float(np.median(inner))
            inner_mad = max(1.4826 * float(np.median(np.abs(inner - inner_med))), 1e-3)
            dark_cut = inner_med - float(req.cargo_z_threshold) * inner_mad
            cargo_frac = float(np.mean(inner < dark_cut))
            # A cage with a distinct dark cargo core shows both darker spots and inner-vs-shell contrast
            is_loaded = cargo_frac >= 0.08 and (shell_med - float(np.percentile(inner, 10))) > 1.5 * inner_mad
            if is_loaded:
                loaded_count += 1
            obj["cargo_loaded"] = bool(is_loaded)
            obj["cargo_area_fraction"] = round(cargo_frac, 4)
        total = len(out["objects"])
        out["summary"].append(
            {
                "key": "cargo_loaded_count",
                "label": "载药/含颗粒封装体" if req.lang != "en" else "Loaded Cages",
                "value": loaded_count,
                "unit": "",
                "kind": "count",
            }
        )
        out["summary"].append(
            {
                "key": "cargo_loading_rate",
                "label": "装载率" if req.lang != "en" else "Loading Rate",
                "value": round(loaded_count / max(total, 1) * 100.0, 1),
                "unit": "%",
                "kind": "percent",
            }
        )
    return out


def register(app: Any) -> None:
    from fastapi import HTTPException

    @app.get("/api/v1/sem/ops")
    def sem_ops(lang: str = "zh") -> dict[str, Any]:
        return {"ops": ops("en" if lang == "en" else "zh")}

    @app.get("/api/v1/sem/recipes")
    def sem_recipes(lang: str = "zh") -> dict[str, Any]:
        return {"recipes": recipes("en" if lang == "en" else "zh")}

    @app.post("/api/v1/sem/calibrate")
    def sem_calibrate(req: CalibrateRequest) -> dict[str, Any]:
        try:
            return calibrate_image(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/v1/sem/process")
    def sem_process(req: ProcessRequest) -> dict[str, Any]:
        try:
            return process_image(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/v1/sem/measure")
    def sem_measure(req: MeasureRequest) -> dict[str, Any]:
        try:
            return measure(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    @app.post("/api/v1/sem/encapsulin")
    def sem_encapsulin(req: EncapsulinRequest) -> dict[str, Any]:
        try:
            return encapsulin_measure(req)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e


__all__ = [
    "CalibrateRequest",
    "EncapsulinRequest",
    "MeasureRequest",
    "ProcessRequest",
    "ProcessingStepPayload",
    "calibrate_image",
    "encapsulin_measure",
    "measure",
    "ops",
    "process_image",
    "recipes",
    "register",
]
