"""F0: score fluorescence segmentation methods on public sets with hand outlines (plan P8).

The data stays outside the repository. Unzip the four downloads (docs/f0_dataset_candidates.md)
into one folder each under ``--data`` (default ``~/VexelData/f0x``):

    BBBC039/   images/*.tif, masks/*.png, metadata/test.txt      (nuclei; the test split, 50 images)
    BBBC038/   <id>/images/<id>.png, <id>/masks/*.png             (nuclei; fluorescence images of stage1_train)
    S-BSST265/ rawimages/*.tif, groundtruth/*.tif, image_description.csv   (Kromp et al.; nuclei)
    BBBC007/   BBBC007_v1_images/*/*, BBBC007_v1_outlines/*/*     (Drosophila nuclei + cells, two channels)
    Galectin3/ {development,test}_cells/{original_png,annotations}  (U2OS whole cells, one channel;
               Zenodo 12193890, CC BY 4.0 - credit Aits lab when showing results; train_cells is left
               for training. An image outlined by several people is scored against the first.)

Methods: ``classical`` always; ``stardist``, ``instanseg`` (and ``cellsam``) when installed in the
Python running this script (``vexel.packs.fluo.models``). The scores are the object-matching ones
used by the 2018 Data Science Bowl and the StarDist paper: a found object matches a true one when
their IoU is above the threshold; AP = TP / (TP + FP + FN), pooled over the images of a set; also
precision, recall and F1 at IoU 0.5, and AP averaged over IoU 0.5-0.9.

Run, e.g.:  python scripts/eval_fluo_f0.py --method classical --method stardist --json f0.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)


# -- matching ------------------------------------------------------------------------------------


def iou_matrix(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """IoU of every true object (rows) with every found object (columns), background left out."""
    t, p = truth.ravel().astype(np.int64), pred.ravel().astype(np.int64)
    _, t = np.unique(t, return_inverse=True)  # renumber 0..n (0 stays background when present)
    _, p = np.unique(p, return_inverse=True)
    nt, np_ = t.max() + 1, p.max() + 1
    inter = np.bincount(t * np_ + p, minlength=nt * np_).reshape(nt, np_)
    area_t, area_p = inter.sum(1, keepdims=True), inter.sum(0, keepdims=True)
    union = area_t + area_p - inter
    iou = inter / np.maximum(union, 1)
    has_bg_t, has_bg_p = (truth == 0).any(), (pred == 0).any()
    return iou[1 if has_bg_t else 0 :, 1 if has_bg_p else 0 :]


def counts(pred: np.ndarray, truth: np.ndarray) -> dict[float, tuple[int, int, int]]:
    """(TP, FP, FN) at each IoU threshold. Above 0.5 a match is unique, so no assignment is needed."""
    iou = iou_matrix(pred, truth)
    nt, np_ = iou.shape
    out = {}
    for th in THRESHOLDS:
        tp = int((iou > th).any(axis=1).sum()) if iou.size else 0
        out[th] = (tp, np_ - tp, nt - tp)
    return out


# -- loading -------------------------------------------------------------------------------------


def _label_colours(rgb: np.ndarray) -> np.ndarray:
    """BBBC039 masks: neighbours get different values in channel 0; each value's pieces are nuclei."""
    from skimage.measure import label

    out = np.zeros(rgb.shape[:2], np.int32)
    n = 0
    for v in np.unique(rgb[..., 0]):
        if v == 0:
            continue
        lab = label(rgb[..., 0] == v, connectivity=1)
        out[lab > 0] = lab[lab > 0] + n
        n += int(lab.max())
    return out


def _from_outlines(outline: np.ndarray) -> np.ndarray:
    """BBBC007: hand-drawn outlines to labels (each closed outline with its inside)."""
    from scipy import ndimage as ndi
    from skimage.measure import label

    line = outline > 0
    inside = label(~line, connectivity=1)
    border = set(np.unique(np.concatenate([inside[0], inside[-1], inside[:, 0], inside[:, -1]]))) - {0}
    sizes = np.bincount(inside.ravel())
    bg = {k for k in border if sizes[k] > 0.05 * line.size} or ({int(np.argmax(sizes[1:]) + 1)} if sizes.size > 1 else set())
    inside[np.isin(inside, list(bg))] = 0
    from skimage.segmentation import expand_labels

    filled = expand_labels(inside, 2)  # give the outline pixels to the object they surround
    filled[~(ndi.binary_fill_holes(line | (inside > 0)))] = 0
    sizes = np.bincount(filled.ravel())
    filled[np.isin(filled, np.nonzero(sizes < 30)[0]) & (filled > 0)] = 0  # gaps in the drawn lines, the corner marks
    return filled.astype(np.int32)


def load_bbbc039(root: Path):
    import tifffile
    from skimage import io

    names = [n.strip() for n in (root / "metadata" / "test.txt").read_text().splitlines() if n.strip()]
    for n in names:
        img = tifffile.imread(root / "images" / n.replace(".png", ".tif")).astype(np.float32)
        yield n, img[None], _label_colours(io.imread(root / "masks" / n)), {"nuclear": 0}


def load_bbbc038(root: Path):
    """Only the fluorescence images: grey (all colour channels equal) with a dark background."""
    from skimage import io

    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        f = d / "images" / f"{d.name}.png"
        if not f.exists():
            continue
        a = io.imread(f)
        rgb = a[..., :3] if a.ndim == 3 else np.stack([a] * 3, -1)
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
            continue  # stained tissue (colour)
        g = rgb[..., 0].astype(np.float32)
        if np.median(g) > 0.5 * g.max():
            continue  # bright-field (light background)
        truth = np.zeros(g.shape, np.int32)
        for i, m in enumerate(sorted((d / "masks").glob("*.png")), 1):
            truth[io.imread(m) > 0] = i
        yield d.name[:12], g[None], truth, {"nuclear": 0}


def load_kromp(root: Path):
    import tifffile

    with open(root / "image_description.csv", encoding="utf-8", errors="replace") as fh:
        rows = {r["Image_Name"]: r for r in csv.DictReader(fh, delimiter=";")}
    for name, r in sorted(rows.items()):
        if r.get("Modality", "FM") != "FM":
            continue
        raw = root / "rawimages" / f"{name}.tif"
        gt = root / "groundtruth" / f"{name}.tif"
        if not raw.exists() or not gt.exists():
            continue
        a = tifffile.imread(raw)
        g = a.max(axis=-1) if a.ndim == 3 else a  # RGB with the DAPI signal in one channel
        yield name, g.astype(np.float32)[None], tifffile.imread(gt).astype(np.int32), {"nuclear": 0, "kind": r.get("Preparation", "")}


def load_bbbc007(root: Path, what: str):
    """Pairs of DNA (d / d0 / D_1UL) and actin (f / d1 / F_2UL) images; ``what`` "nuclei" or "cells"."""
    from skimage import io

    pairs = {}
    for f in glob.glob(str(root / "BBBC007_v1_images" / "*" / "*.tif")):
        p = Path(f)
        stem = p.stem
        for dna, act in (("d0", "d1"), ("_D_1UL", "_F_2UL"), ("d", "f")):
            if stem.endswith(dna):
                pairs.setdefault(stem[: -len(dna)], {})["dna"] = p
                break
            if stem.endswith(act):
                pairs.setdefault(stem[: -len(act)], {})["actin"] = p
                break
    for key, pr in sorted(pairs.items()):
        if "dna" not in pr or "actin" not in pr:
            continue
        src = pr["dna"] if what == "nuclei" else pr["actin"]
        outline = io.imread(Path(str(src).replace("BBBC007_v1_images", "BBBC007_v1_outlines")))
        outline = outline.max(axis=-1) if outline.ndim == 3 else outline
        grey = [(a.max(axis=-1) if a.ndim == 3 else a) for a in (io.imread(pr["dna"]), io.imread(pr["actin"]))]  # some are saved as RGB
        img = np.stack(grey).astype(np.float32)
        yield key, img, _from_outlines(outline), {"nuclear": 0, "cytoplasm": 1 if what == "cells" else None}


def load_galectin(root: Path):
    """EGFP-Galectin-3 whole cells: one grey channel, annotations one colour per cell."""
    from PIL import Image

    for split in ("development_cells", "test_cells"):
        for f in sorted((root / split / "original_png").glob("*.png")) if (root / split).is_dir() else []:
            ann = sorted((root / split / "annotations").glob(f"{f.stem}_*.png"))
            if not ann:
                continue
            a = np.asarray(Image.open(ann[0]))[..., :3].reshape(-1, 3).astype(np.int64)
            key = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
            truth = np.unique(key, return_inverse=True)[1].reshape(Image.open(ann[0]).size[::-1])  # black (0) sorts first
            img = np.asarray(Image.open(f), np.float32)
            yield f.stem[-12:], img[None], truth.astype(np.int32), {"nuclear": None, "cytoplasm": 0}


SETS = {
    "BBBC039": ("nuclei", lambda r: load_bbbc039(r / "BBBC039")),
    "BBBC038-fluo": ("nuclei", lambda r: load_bbbc038(r / "BBBC038")),
    "S-BIAD634": ("nuclei", lambda r: load_kromp(r / "S-BSST265")),
    "BBBC007-nuclei": ("nuclei", lambda r: load_bbbc007(r / "BBBC007", "nuclei")),
    "BBBC007-cells": ("cells", lambda r: load_bbbc007(r / "BBBC007", "cells")),
    "Galectin3-cells": ("cells", lambda r: load_galectin(r / "Galectin3")),
}


# -- running -------------------------------------------------------------------------------------


PICKS: dict[str, int] = {}  # consensus: how often each method was picked


def predict(method: str, img: np.ndarray, roles: dict, task: str) -> np.ndarray:
    from vexel.packs.fluo import segment as sg

    cyto = roles.get("cytoplasm") if task == "cells" else None
    if method == "consensus":  # S1: every usable method, the one the others agree with most
        from vexel.packs.fluo.consensus import choose

        ranked = choose(img, roles.get("nuclear"), cyto)
        PICKS[ranked[0].method] = PICKS.get(ranked[0].method, 0) + 1
        lab = ranked[0].labels(task == "cells")
        return np.asarray(lab if lab is not None else np.zeros(img.shape[-2:], np.int32), np.int32)
    seg = sg.segment(img, roles.get("nuclear"), cyto, method=method)
    if method != "classical" and "classical" in seg.used and method not in seg.used:
        raise RuntimeError(f"{method} did not run: {seg.note}")
    lab = seg.cells if task == "cells" else seg.nuclei
    if lab is None:
        lab = seg.cells if seg.cells is not None else seg.nuclei
    return np.asarray(lab, np.int32)


def evaluate(sets: list[str], methods: list[str], data: Path, limit: int | None) -> list[dict]:
    rows = []
    for s in sets:
        task, loader = SETS[s]
        samples = list(loader(data))
        if limit:
            samples = samples[:limit]
        if not samples:
            print(f"{s}: no images found under {data}", file=sys.stderr)
            continue
        for m in methods:
            tot = {th: [0, 0, 0] for th in THRESHOLDS}
            per_image, secs = [], 0.0
            for name, img, truth, roles in samples:
                t0 = time.perf_counter()
                try:
                    pred = predict(m, img, roles, task)
                except Exception as e:  # noqa: BLE001  one failing method should not stop the table
                    print(f"{s} {m} {name}: {type(e).__name__}: {e}", file=sys.stderr)
                    break
                secs += time.perf_counter() - t0
                c = counts(pred, truth)
                for th in THRESHOLDS:
                    for k in range(3):
                        tot[th][k] += c[th][k]
                tp, fp, fn = c[0.5]
                per_image.append(tp / max(tp + fp + fn, 1))
            else:
                ap = {th: tot[th][0] / max(sum(tot[th]), 1) for th in THRESHOLDS}
                tp, fp, fn = tot[0.5]
                p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
                rows.append({"set": s, "task": task, "method": m, "images": len(samples), "objects": tp + fn,
                             "ap50": round(ap[0.5], 4), "ap75": round(ap[0.75], 4), "ap50_90": round(float(np.mean(list(ap.values()))), 4),
                             "precision50": round(p, 4), "recall50": round(r, 4), "f1_50": round(2 * p * r / max(p + r, 1e-9), 4),
                             "ap50_image_mean": round(float(np.mean(per_image)), 4), "seconds_per_image": round(secs / len(samples), 2)})  # fmt: skip
                if m == "consensus":
                    rows[-1]["picked"] = dict(PICKS)
                    PICKS.clear()
                print(json.dumps(rows[-1]))
    return rows


def table(rows: list[dict]) -> str:
    head = "| 数据集 | 方法 | 图 | 真值对象 | AP50 | AP75 | AP50–90 | 精确率 | 召回率 | F1 | 秒/张 |"
    out = [head, "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for r in rows:
        out.append(f"| {r['set']} | {r['method']} | {r['images']} | {r['objects']} | {r['ap50']:.3f} | {r['ap75']:.3f} | {r['ap50_90']:.3f} | "
                   f"{r['precision50']:.3f} | {r['recall50']:.3f} | {r['f1_50']:.3f} | {r['seconds_per_image']:.1f} |")  # fmt: skip
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=os.path.expanduser("~/VexelData/f0x"))
    ap.add_argument("--set", action="append", choices=list(SETS), help="default: all")
    ap.add_argument("--method", action="append", help="classical, stardist, instanseg, cellsam, consensus (default: classical)")
    ap.add_argument("--limit", type=int, help="only the first N images of each set (a quick look)")
    ap.add_argument("--json", help="also write the rows here")
    ap.add_argument("--baseline", help="AP50 per method and set (scripts/f0_baseline.json); exit 1 if a score drops")
    ap.add_argument("--tolerance", type=float, default=0.02, help="allowed drop in AP50 against --baseline (default 0.02)")
    a = ap.parse_args()
    rows = evaluate(a.set or list(SETS), a.method or ["classical"], Path(a.data), a.limit)
    print(table(rows))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.baseline:
        drops = compare(rows, json.loads(Path(a.baseline).read_text(encoding="utf-8")), a.tolerance)
        for d in drops:
            print(f"DROP: {d}", file=sys.stderr)
        return 1 if drops else 0
    return 0


def compare(rows: list[dict], baseline: dict, tolerance: float) -> list[str]:
    """Scores below the baseline by more than ``tolerance`` (AP50), one line each."""
    out = []
    for r in rows:
        want = baseline.get(r["method"], {}).get(r["set"])
        if want is not None and r["ap50"] < want - tolerance:
            out.append(f"{r['method']} on {r['set']}: AP50 {r['ap50']:.3f}, baseline {want:.3f}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
