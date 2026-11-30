"""Droplets with cells: a trained model (ONNX, through the desktop's tiled inference) against the
classical route (circle detection; spot counting with ``droplet.inclusions``), on synthetic test
frames it has never seen and on the real Droplet-Bead frames (0.8 plan, steps B and C).

    uv run --extra sem python tests/benchmarks/droplet_model_eval.py MODEL.onnx [--n 20] [--size 512] [--out report.md]

Synthetic part, per scene:

- droplets: object F1 at IoU 0.5; the classical circle detection is given the true droplet size
  (+-30 %) and no motion gate (single frames), which favours it;
- cells per droplet, on droplets fully in view: exact and within +-1. "Given droplets" counts
  into the true droplet outlines, so it measures the counting alone; the classical counter is
  given the true cell diameter (also favourable) and otherwise the ``droplet_encapsulation``
  recipe's settings. "End to end" counts the model's cells into the model's droplets (a droplet
  the model missed counts as wrong).

Real part: the Droplet-Bead frames (Roboflow Universe hrithikxoml/droplet-bead v1, CC BY 4.0;
``Droplet-Bead.v1i.yolo26.zip`` in ``$VEXEL_REALDATA``, default ``microfluidics dataset/``), with
the same truth rule as ``bead_counting_eval.py``. The model never saw them, and nothing is tuned
on them; the classical numbers for comparison are in docs/eval_cell_counting.md.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

TEST_SEED = 910_000_000  # training uses seed * 1_000_003 + i with small seeds: no overlap
ROOT = Path(__file__).resolve().parents[2]


def _inside_ids(lab: np.ndarray) -> set[int]:
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
    return {int(i) for i in np.unique(lab) if i > 0 and i not in edge}


def _centroid_counts(cells: np.ndarray, into: np.ndarray) -> dict[int, int]:
    out: dict[int, int] = collections.Counter()
    n = int(cells.max())
    if n:
        for y, x in ndi.center_of_mass(np.ones_like(cells), cells, range(1, n + 1)):
            d = int(into[min(int(round(y)), into.shape[0] - 1), min(int(round(x)), into.shape[1] - 1)])
            if d:
                out[d] += 1
    return out


def _match(truth: np.ndarray, found: np.ndarray) -> dict[int, int]:
    """Truth droplet -> found droplet with IoU >= 0.5."""
    both = (truth > 0) & (found > 0)
    nt, nf = int(truth.max()) + 1, int(found.max()) + 1
    inter = np.bincount(truth[both].astype(np.int64) * nf + found[both], minlength=nt * nf).reshape(nt, nf)
    at, af = np.bincount(truth.ravel(), minlength=nt), np.bincount(found.ravel(), minlength=nf)
    iou = inter / np.maximum(at[:, None] + af[None, :] - inter, 1)
    out = {}
    for i in range(1, nt):
        j = int(iou[i].argmax())
        if j and iou[i, j] >= 0.5:
            out[i] = j
    return out


def synthetic(model, n: int, size: int) -> list[str]:  # noqa: ANN001
    from vexel.ops.segment import CirclesParams, circles
    from vexel.packs.droplet.ops import InclusionParams, inclusions
    from vexel.runtime.instances import score
    from vexel.synthetic.droplet_frames import SCENES, counts, sample

    rows: dict[tuple[str, str], list] = collections.defaultdict(list)
    t_model = t_cls = 0.0
    for si, scene in enumerate(SCENES):
        for k in range(n):
            img, drops, cells, spec = sample(size, seed=TEST_SEED + si * 10_000 + k, scene=scene)
            t = time.perf_counter()
            maps = model.maps(img)
            m_drops = model.instances(img, 0, maps=maps, min_area=40)
            m_cells = model.instances(img, 1, maps=maps, min_area=6)
            t_model += time.perf_counter() - t
            t = time.perf_counter()
            c_drops = circles(CirclesParams(min_diameter_px=0.7 * spec.droplet_d, max_diameter_px=1.3 * spec.droplet_d, motion_threshold=0),
                              None, image=img, contrast=img).outputs["labels"]  # fmt: skip
            inc = inclusions(InclusionParams(polarity="dark", cell_diameter_px=spec.cell_d, edge_margin_px=3, background="radial",
                                             relative_floor=0.3), None, image=img, labels=drops).outputs["table"]  # fmt: skip
            t_cls += time.perf_counter() - t
            rows[(scene, "drop_model")].append(score(drops, m_drops).f1)
            rows[(scene, "drop_cls")].append(score(drops, c_drops).f1)
            truth = counts(drops, cells)
            given = _centroid_counts(m_cells, drops)
            cls = dict(zip(inc["label"].astype(int), inc["n_inclusions"]))
            match = _match(drops, m_drops)
            e2e = _centroid_counts(m_cells, m_drops)
            for d in _inside_ids(drops):
                tr = truth.get(d, 0)
                rows[(scene, "truth")].append(tr)
                rows[(scene, "given_model")].append(given.get(d, 0))
                c = cls.get(d, np.nan)
                rows[(scene, "given_cls")].append(c if np.isfinite(c) else -9)
                rows[(scene, "e2e_model")].append(e2e.get(match[d], 0) if d in match else -9)
                rows[(scene, "style")].append(spec.cell_style)

    def acc(scene_keys, key, within=0):
        tr = np.concatenate([rows[(s, "truth")] for s in scene_keys])
        pr = np.concatenate([rows[(s, key)] for s in scene_keys])
        return float(np.mean(np.abs(tr - pr) <= within)), int(len(tr)), float(np.mean(pr[pr >= 0])) if (pr >= 0).any() else 0.0, float(tr.mean())

    out = [f"## 合成测试帧（每种场景 {n} 张，{size}×{size}）", "",
           "| 场景 | 液滴 F1 模型 / 圆检测 | 液滴数 | 细胞数完全正确：模型 / 经典（给定液滴） | ±1 内：模型 / 经典 | 端到端完全正确（模型） | 平均真值 / 模型 / 经典 |",
           "| :-- | --: | --: | --: | --: | --: | --: |"]  # fmt: skip
    for scene in [*SCENES, "all"]:
        keys = SCENES if scene == "all" else (scene,)
        fm = np.mean(np.concatenate([rows[(s, "drop_model")] for s in keys]))
        fc = np.mean(np.concatenate([rows[(s, "drop_cls")] for s in keys]))
        gm, nd, mm, mt = acc(keys, "given_model")
        gc, _, mc, _ = acc(keys, "given_cls")
        gm1, gc1 = acc(keys, "given_model", 1)[0], acc(keys, "given_cls", 1)[0]
        em = acc(keys, "e2e_model")[0]
        name = "**全部**" if scene == "all" else scene
        out.append(f"| {name} | {fm:.3f} / {fc:.3f} | {nd} | {gm:.1%} / {gc:.1%} | {gm1:.1%} / {gc1:.1%} | {em:.1%} | {mt:.2f} / {mm:.2f} / {mc:.2f} |")
    out += ["", "按细胞样式（全部场景，给定液滴）：", "", "| 样式 | 液滴数 | 模型完全正确 | 经典完全正确 |", "| :-- | --: | --: | --: |"]
    tr = np.concatenate([rows[(s, "truth")] for s in SCENES])
    st = np.concatenate([rows[(s, "style")] for s in SCENES])
    gm = np.concatenate([rows[(s, "given_model")] for s in SCENES])
    gc = np.concatenate([rows[(s, "given_cls")] for s in SCENES])
    for style in ("disc", "bead", "halo"):
        m = st == style
        if m.any():
            out.append(f"| {style} | {int(m.sum())} | {np.mean(gm[m] == tr[m]):.1%} | {np.mean(gc[m] == tr[m]):.1%} |")
    n_img = len(SCENES) * n
    out += ["", f"每张图 CPU 时间：模型 {t_model / n_img:.2f} s（两个头，含拆分），经典 {t_cls / n_img:.2f} s（圆检测 + 计数）。"]
    return out


def droplet_bead(model) -> list[str]:  # noqa: ANN001
    import imageio.v3 as iio
    import pandas as pd
    from skimage.transform import resize

    path = Path(os.environ.get("VEXEL_REALDATA", ROOT / "microfluidics dataset")) / "Droplet-Bead.v1i.yolo26.zip"
    if not path.exists():
        return ["## Droplet-Bead", "", f"跳过：没有找到 {path.name}。"]
    work = Path(tempfile.mkdtemp(prefix="vexel-beads-"))
    with zipfile.ZipFile(path) as zf:
        zf.extractall(work)
    top, bottom = 220, 420
    h_out = round((bottom - top) * 9 / 16)
    sy = h_out / (bottom - top)
    frames, truth = [], []
    paths = sorted(work.glob("*/images/*.jpg"), key=lambda p: int(re.search(r"mp4-(\d+)", p.name).group(1)))
    for t, im in enumerate(paths):
        g = iio.imread(im).astype(np.float32).mean(-1)[top:bottom]
        frames.append(resize(g, (h_out, g.shape[1]), order=1, anti_aliasing=True, preserve_range=True))
        for line in (im.parent.parent / "labels" / (im.stem + ".txt")).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c, x, y, w, h = line.split()
                x, y, w, h = (float(v) * 640 for v in (x, y, w, h))
                truth.append({"frame": t, "cls": "bead" if c == "0" else "droplet", "x": x, "y": (y - top) * sy, "w": w, "h": h * sy,
                              "split": im.parent.parent.name})  # fmt: skip
    truth = pd.DataFrame(truth)
    W = frames[0].shape[1]
    drops, beads = truth[truth.cls == "droplet"].copy(), truth[truth.cls == "bead"]
    drops["x0"], drops["x1"], drops["y0"], drops["y1"] = drops.x - drops.w / 2, drops.x + drops.w / 2, drops.y - drops.h / 2, drops.y + drops.h / 2
    drops = drops[(drops.x0 > 2) & (drops.x1 < W - 3)]
    drops["n_true"] = [int(((beads.frame == d.frame) & (beads.x > d.x0) & (beads.x < d.x1) & (beads.y > d.y0) & (beads.y < d.y1)).sum())
                       for d in drops.itertuples()]  # fmt: skip
    found, pred = 0, []
    n_det = 0
    for t, fr in enumerate(frames):
        maps = model.maps(fr)
        md = model.instances(fr, 0, maps=maps, min_area=40)
        mc = model.instances(fr, 1, maps=maps, min_area=6)
        n_det += len(_inside_ids(md))
        cnt = _centroid_counts(mc, md)
        cen = ndi.center_of_mass(np.ones_like(md), md, range(1, int(md.max()) + 1)) if md.max() else []
        for d in drops[drops.frame == t].itertuples():
            cand = [(i, (y - d.y) ** 2 + (x - d.x) ** 2) for i, (y, x) in enumerate(cen, 1) if d.x0 < x < d.x1 and d.y0 < y < d.y1]
            if cand:
                found += 1
                pred.append((d.n_true, cnt.get(min(cand, key=lambda c: c[1])[0], 0), d.split))
            else:
                pred.append((d.n_true, None, d.split))
    k = [(a, b, s) for a, b, s in pred if b is not None]
    tr = np.array([a for a, _, _ in k])
    pr = np.array([b for _, b, _ in k])
    held = np.array([s != "train" for _, _, s in k])
    conf = pd.crosstab(pd.Series(np.minimum(tr, 3), name="truth"), pd.Series(np.minimum(pr, 3), name="model"))
    return ["## 真实数据：Droplet-Bead（35 帧，模型没见过，未调参）", "",
            f"标注液滴（完整在视野内）{len(drops)} 个，模型找到 {found} 个；模型在 35 帧里共找出 {n_det} 个完整液滴。", "",
            "| 方法 | 找到 / 标注 | 完全正确 | 留出帧完全正确 | ±1 内 | 平均真值 | 平均计数 |", "| :-- | --: | --: | --: | --: | --: | --: |",
            f"| 模型（不手填设置） | {found} / {len(drops)} | {np.mean(tr == pr):.0%} | {np.mean(tr[held] == pr[held]):.0%} | "
            f"{np.mean(np.abs(tr - pr) <= 1):.0%} | {tr.mean():.2f} | {pr.mean():.2f} |",
            "| 经典，自动规划（eval_cell_counting.md） | 89 / 103 | 2% | 0% | – | 0.79 | 5.55 |",
            "| 经典，按训练帧调好计数阈值（同上） | 94 / 103 | 74% | 87% | – | 0.81 | 0.82 |", "",
            "混淆矩阵（行：真值，列：模型，3 表示 3 个及以上）：", "", "```", conf.to_string(), "```"]  # fmt: skip


def main() -> int:
    from vexel.runtime.instances import OnnxInstanceModel

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20, help="frames per scene")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args()
    model = OnnxInstanceModel(args.model, tile=args.tile, overlap=64, device="cpu")
    out = [f"# 液滴与细胞：模型 vs 经典路线（模型 `{Path(args.model).parent.name}`）", ""]
    out += synthetic(model, args.n, args.size)
    if not args.skip_real:
        out += [""] + droplet_bead(model)
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
