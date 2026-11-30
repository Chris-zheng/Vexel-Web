"""Droplet-Bead (Roboflow Universe hrithikxoml/droplet-bead v1, CC BY 4.0) as a training bundle:
the frames of one Roboflow split, droplet and bead boxes turned into instance labels (the
ellipse inside each box). Used to check fine-tuning on real annotations against the classical
route tuned on the same frames (docs/eval_cell_counting.md); the other splits stay for testing.

    uv run python tests/benchmarks/droplet_bead_bundle.py OUT.zip [--split train]

Frames are un-stretched as in ``bead_counting_eval.py``. Boxes are not outlines: the ellipse is
close for round droplets and beads, so the droplet outlines learnt from it are approximate
(sizes are measured by the deterministic steps anyway).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOP, BOTTOM = 220, 420


def frames(split: str):  # noqa: ANN201
    import imageio.v3 as iio
    from skimage.transform import resize

    path = Path(os.environ.get("VEXEL_REALDATA", ROOT / "microfluidics dataset")) / "Droplet-Bead.v1i.yolo26.zip"
    work = Path(tempfile.mkdtemp(prefix="vexel-beads-"))
    with zipfile.ZipFile(path) as zf:
        zf.extractall(work)
    h_out = round((BOTTOM - TOP) * 9 / 16)
    sy = h_out / (BOTTOM - TOP)
    for im in sorted((work / split / "images").glob("*.jpg"), key=lambda p: int(re.search(r"mp4-(\d+)", p.name).group(1))):
        g = iio.imread(im).astype(np.float32).mean(-1)[TOP:BOTTOM]
        g = resize(g, (h_out, g.shape[1]), order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)
        boxes = []
        for line in (im.parent.parent / "labels" / (im.stem + ".txt")).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c, x, y, w, h = line.split()
                x, y, w, h = (float(v) * 640 for v in (x, y, w, h))
                boxes.append(("bead" if c == "0" else "droplet", x, (y - TOP) * sy, w, h * sy))
        yield im.stem, g, boxes


def ellipses(shape: tuple[int, int], boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]] + 0.5
    lab = np.zeros(shape, np.int32)
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        lab[((xx - x) / (w / 2)) ** 2 + ((yy - y) / (h / 2)) ** 2 <= 1] = i
    return lab


def main() -> int:
    from vexel.train.bundle import Bundle, Sample, write

    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", default="train", choices=("train", "valid", "test"))
    args = ap.parse_args()
    samples = []
    for name, img, boxes in frames(args.split):
        drops = ellipses(img.shape, [b[1:] for b in boxes if b[0] == "droplet"])
        beads = ellipses(img.shape, [b[1:] for b in boxes if b[0] == "bead"])
        samples.append(Sample(img, {"droplets": drops, "cells": beads}, name))
    sha = write(args.out, Bundle("droplet_cells", ["droplets", "cells"], "CC BY 4.0 (Roboflow Universe hrithikxoml/droplet-bead v1)", False,
                                 samples, f"Droplet-Bead {args.split} split, boxes as ellipses"))  # fmt: skip
    print(f"{args.out}: {len(samples)} frames, sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
