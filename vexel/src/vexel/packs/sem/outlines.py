"""Particle outlines as label images: a starting point to correct, and ground truth to save.

A label image is the size of the micrograph file (data bar included): 0 background, 1..n one
particle each (PNG or TIFF, 16-bit; a colour-coded image works too, one colour per particle).
That is the layout ``vexel sem benchmark`` reads (``images/a.tif`` + ``labels/a.png``).

Imported outlines are copied into ``~/.vexel/sem/outlines/<sha256>.png`` and a particle
measurement names them (``AnalysisSpec.outlines``); the measurement then starts from them
instead of finding particles, and the person's corrections apply on top as usual - so the
record stays reproducible even when the file it came from moves. Nothing leaves the computer.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

LABEL_EXT = (".png", ".tif", ".tiff")
DRAFT_DIRS = ("labels", "labels_draft", "segmaps", "masks")  # looked for next to images/, in this order


def store_dir() -> Path:
    return Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel")) / "sem" / "outlines"


def read(path: str | Path, shape: tuple[int, int] | None = None) -> np.ndarray:
    """An instance label image as int32, numbered 1..n (``shape``: the image's, checked; a
    transposed file is turned)."""
    from vexel.packs.sem.benchmark import _read_labels

    if shape is None:
        from PIL import Image

        shape = np.asarray(Image.open(path)).shape[:2]
    return _read_labels(Path(path), tuple(shape))


def write(labels: np.ndarray, path: str | Path) -> Path:
    """Save labels as a 16-bit PNG (or TIFF by the suffix), renumbered 1..n."""
    from PIL import Image

    lab = np.asarray(labels)
    lab = np.unique(lab, return_inverse=True)[1].reshape(lab.shape) if lab.max() else lab
    if lab.max() > 65535:
        raise ValueError(f"{int(lab.max())} particles: more than a 16-bit label image holds")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(p, lab.astype(np.uint16))
    else:
        Image.fromarray(lab.astype(np.uint16)).save(p)
    return p


def store(labels: np.ndarray) -> str:
    """Keep a copy in the outline store; returns its key (SHA-256 of the labels)."""
    lab = np.ascontiguousarray(np.asarray(labels, np.int32))
    h = hashlib.sha256(np.asarray(lab.shape, np.int64).tobytes() + lab.tobytes()).hexdigest()
    path = store_dir() / f"{h}.png"
    if not path.exists():
        write(lab, path)
    return h


def load(key: str) -> np.ndarray:
    path = store_dir() / f"{key}.png"
    if not path.exists():
        raise ValueError(f"导入的颗粒轮廓不在这台电脑上（{key[:12]}…）：请重新导入")
    return read(path)


def region(key: str, box: tuple[int, int, int, int], shape: tuple[int, int] | None = None) -> np.ndarray:
    """The stored outlines inside ``box`` (x0, y0, x1, y1 image pixels), numbered 1..n; the part
    of ``box`` outside the label image is background."""
    lab = load(key)
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0), np.int32)
    h, w = min(y1, lab.shape[0]) - y0, min(x1, lab.shape[1]) - x0
    if h > 0 and w > 0:
        out[:h, :w] = lab[y0 : y0 + h, x0 : x0 + w]
    return np.unique(out, return_inverse=True)[1].reshape(out.shape).astype(np.int32)


def _dirs(image: Path) -> list[Path]:
    """Folders where an image's label file may be: next to ``images/`` (labels/, labels_draft/,
    ...) or next to the image itself."""
    roots = [image.parent.parent] if image.parent.name.lower() == "images" else []
    roots.append(image.parent)
    return [r / d for r in roots for d in DRAFT_DIRS if (r / d).is_dir()]


def find_for(image: str | Path) -> Path | None:
    """A label file with the image's stem in a labels folder near it (labels/ before
    labels_draft/: corrected ground truth before machine drafts)."""
    p = Path(image)
    for d in _dirs(p):
        for ext in LABEL_EXT:
            q = d / (p.stem + ext)
            if q.is_file():
                return q
    return None


def save_path_for(image: str | Path) -> Path:
    """Where ground truth for an image goes: ``labels/<stem>.png`` next to ``images/``, or next
    to the image when it is not in an ``images`` folder."""
    p = Path(image)
    root = p.parent.parent if p.parent.name.lower() == "images" else p.parent
    return root / "labels" / f"{p.stem}.png"


__all__ = ["DRAFT_DIRS", "find_for", "load", "read", "region", "save_path_for", "store", "store_dir", "write"]
