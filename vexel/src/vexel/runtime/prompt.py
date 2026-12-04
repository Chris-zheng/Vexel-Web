"""Click-to-outline with Segment Anything (SAM 2.1 by default; any SAM exported the same way,
``vexel.train.sam_export``): onnxruntime only, no torch.

SAM sees a square crop around the click, resized to 1024 x 1024, so the crop sets the scale: a
particle 20 pixels wide in a 4096-pixel image would be 5 pixels to SAM if it saw the whole image.
The window passes the part of the image on screen (what the person has zoomed to). The crop is
encoded once and cached; every further click, and every change of the threshold, only runs the
small decoder or re-thresholds the logits (instant).

The result keeps the three candidate masks as logits at the crop's resolution: ``mask`` picks the
one SAM rates best (or ``index``), thresholds it (``threshold`` in logit units: lower = larger
region, the mouse wheel moves it), keeps the part under the positive clicks and fills holes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
MIN_CROP = 128  # px: below this SAM would see blown-up pixels


@dataclass
class PromptResult:
    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels (may reach outside the image: padded)
    logits: np.ndarray  # (3, h, w) at the crop's resolution
    iou: np.ndarray  # (3,) predicted quality
    points: list[tuple[float, float]]
    labels: list[int]

    @property
    def best(self) -> int:
        return int(np.argmax(self.iou))

    def mask(self, shape: tuple[int, int], threshold: float = 0.0, index: int | None = None) -> np.ndarray:
        """Boolean mask over the whole image (``shape``): the chosen candidate above ``threshold``,
        only the connected parts that hold a positive click, holes filled."""
        from scipy import ndimage as ndi

        k = self.best if index is None else index
        m = self.logits[k] > threshold
        x0, y0, x1, y1 = self.crop
        pos = [(x - x0, y - y0) for (x, y), lab in zip(self.points, self.labels) if lab == 1]
        lab, _ = ndi.label(m)
        keep = {int(lab[int(y), int(x)]) for x, y in pos if 0 <= int(y) < m.shape[0] and 0 <= int(x) < m.shape[1]} - {0}
        m = np.isin(lab, list(keep)) if keep else np.zeros_like(m)
        m = ndi.binary_fill_holes(m)
        out = np.zeros(shape, bool)
        iy0, ix0, iy1, ix1 = max(y0, 0), max(x0, 0), min(y1, shape[0]), min(x1, shape[1])
        if iy1 > iy0 and ix1 > ix0:
            out[iy0:iy1, ix0:ix1] = m[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
        return out


def square_crop(view: tuple[float, float, float, float], shape: tuple[int, int], at: tuple[float, float]) -> tuple[int, int, int, int]:
    """The square SAM should see: the visible part of the image (``view`` = x0, y0, x1, y1),
    made square around its centre (at least ``MIN_CROP``, at most the image's longer side), moved
    so that the click ``at`` is well inside."""
    h, w = shape
    vx0, vy0, vx1, vy1 = view
    side = int(round(min(max(vx1 - vx0, vy1 - vy0, MIN_CROP), max(h, w))))
    cx, cy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
    x, y = at
    margin = side / 4
    cx = min(max(cx, x - side / 2 + margin), x + side / 2 - margin)  # the click not at the crop's edge
    cy = min(max(cy, y - side / 2 + margin), y + side / 2 - margin)
    x0 = int(round(min(max(cx - side / 2, 0), max(w - side, 0)))) if side <= w else int(round(cx - side / 2))
    y0 = int(round(min(max(cy - side / 2, 0), max(h - side, 0)))) if side <= h else int(round(cy - side / 2))
    return x0, y0, x0 + side, y0 + side


class SamOnnx:
    def __init__(self, encoder: str | Path, decoder: str | Path, device: str | None = "cpu") -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        from vexel.runtime.inference import select_onnx_providers

        opts = ort.SessionOptions()
        self.encoder = ort.InferenceSession(str(encoder), opts, providers=select_onnx_providers(device))
        self.decoder = ort.InferenceSession(str(decoder), opts, providers=select_onnx_providers(device))
        self._cache: tuple[bytes, tuple[np.ndarray, ...]] | None = None
        self.ref = "sam"  # <id>@<version> once loaded from an imported model

    @staticmethod
    def _input(image: np.ndarray, crop: tuple[int, int, int, int], gain: tuple[float, float] | None) -> np.ndarray:
        from skimage.transform import resize

        x0, y0, x1, y1 = crop
        h, w = image.shape[:2]
        a = np.asarray(image, np.float32)
        if a.ndim == 3:
            a = a[..., :3].mean(-1)
        patch = a[max(y0, 0) : min(y1, h), max(x0, 0) : min(x1, w)]
        pad = ((max(-y0, 0), max(y1 - h, 0)), (max(-x0, 0), max(x1 - w, 0)))
        if any(p for pp in pad for p in pp):
            patch = np.pad(patch, pad, mode="reflect" if min(patch.shape) > 1 else "edge")
        lo, hi = gain if gain is not None else np.percentile(patch, (0.5, 99.5))
        u = np.clip((patch - lo) / max(float(hi - lo), 1e-6), 0, 1)
        if gain is not None:  # the caller's grey range in 0-255 steps, as an 8-bit image would be
            u = np.round(u * 255) / 255
        u = resize(u, (SIZE, SIZE), order=1, anti_aliasing=u.shape[0] > SIZE, preserve_range=True).astype(np.float32)
        return ((np.repeat(u[None], 3, 0) - MEAN) / STD)[None].astype(np.float32)

    def embed(self, image: np.ndarray, crop: tuple[int, int, int, int], gain: tuple[float, float] | None = None) -> tuple[np.ndarray, ...]:
        a = np.ascontiguousarray(image)
        key = hashlib.blake2b(a.tobytes(), digest_size=16).digest() + repr((a.shape, crop, gain)).encode()
        if self._cache is None or self._cache[0] != key:
            x = self._input(image, crop, gain)
            self._cache = (key, tuple(self.encoder.run(None, {"image": x})))
        return self._cache[1]

    def decode(self, image: np.ndarray, points: list[tuple[float, float]], labels: list[int], *, crop: tuple[int, int, int, int],
               gain: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """SAM's raw output for these prompts: (3, 256, 256) logits over the crop and the (3,)
        predicted qualities (``predict`` resizes the logits to the crop). Labels 2 and 3 are a
        box's top-left and bottom-right corners."""
        embed, hr0, hr1 = self.embed(image, crop, gain)
        x0, y0, x1, y1 = crop
        side_x, side_y = x1 - x0, y1 - y0
        pts = np.array([[[(x - x0) / side_x * SIZE, (y - y0) / side_y * SIZE] for x, y in points]], np.float32)
        masks, iou = self.decoder.run(None, {"image_embed": embed, "high_res_0": hr0, "high_res_1": hr1, "point_coords": pts,
                                             "point_labels": np.array([labels], np.int32)})  # fmt: skip
        return masks[0].astype(np.float32), iou[0].astype(np.float32)

    def predict(self, image: np.ndarray, points: list[tuple[float, float]], labels: list[int], *, crop: tuple[int, int, int, int],
                gain: tuple[float, float] | None = None) -> PromptResult:  # fmt: skip
        """Candidate masks for clicks ``points`` ([x, y] in image pixels; ``labels`` 1 = the object,
        0 = not part of it) inside ``crop``."""
        from skimage.transform import resize

        embed, hr0, hr1 = self.embed(image, crop, gain)
        x0, y0, x1, y1 = crop
        side_x, side_y = x1 - x0, y1 - y0
        pts = np.array([[[(x - x0) / side_x * SIZE, (y - y0) / side_y * SIZE] for x, y in points]], np.float32)
        masks, iou = self.decoder.run(None, {"image_embed": embed, "high_res_0": hr0, "high_res_1": hr1, "point_coords": pts,
                                             "point_labels": np.array([labels], np.int32)})  # fmt: skip
        logits = np.stack([resize(m, (side_y, side_x), order=1, preserve_range=True, anti_aliasing=False) for m in masks[0]]).astype(np.float32)
        return PromptResult(crop, logits, iou[0].astype(np.float32), [tuple(map(float, p)) for p in points], [int(v) for v in labels])


def load(ref: str | None = None) -> SamOnnx | None:
    """The imported SAM (the newest version, or ``ref``), or None when there is none or this
    computer cannot run models."""
    from vexel.runtime.model_store import prompt_models, supported

    if supported() is not None:
        return None
    models = prompt_models()
    if ref is not None:
        models = [m for m in models if m[0].ref == ref]
    if not models:
        return None
    card, folder = models[-1]
    sam = SamOnnx(folder / card.file, folder / card.output["files"]["decoder"]["file"])
    sam.ref = card.ref
    return sam


__all__ = ["MIN_CROP", "PromptResult", "SamOnnx", "load", "square_crop"]
