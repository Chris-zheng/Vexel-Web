"""SEM particles: a trained model (ONNX, through the desktop's tiled inference) against the
threshold route, on synthetic test images it has never seen (0.8 plan, steps B and C).

    uv run --extra sem python tests/benchmarks/particle_model_eval.py MODEL.onnx [--n 20] [--size 512] [--out report.md]

Test images use seeds far from any training seed and are larger than the training crops (the
tiling is part of what is tested). Scores per layout: object F1 at IoU 0.5, count error,
median diameter error of matched particles, merges and splits. Objects touching the image border
are left out on both sides (as in the measurement).
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

TEST_SEED = 900_000_000  # training uses seed * 1_000_003 + i with small seeds: no overlap


def main() -> int:
    from vexel.packs.sem.objects import particles
    from vexel.runtime.instances import OnnxInstanceModel, score
    from vexel.synthetic.particles import LAYOUTS, sample

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=20, help="images per layout")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    model = OnnxInstanceModel(args.model, tile=args.tile, overlap=32, device="cpu")
    rows: dict[str, dict[str, list]] = collections.defaultdict(lambda: collections.defaultdict(list))
    t_model = t_thr = 0.0
    for li, layout in enumerate(LAYOUTS):
        for k in range(args.n):
            img, lab, spec = sample(args.size, seed=TEST_SEED + li * 10_000 + k, layout=layout)
            t = time.perf_counter()
            found = model.instances(img)
            t_model += time.perf_counter() - t
            t = time.perf_counter()
            thr = particles(img, feature="dark" if spec.dark else "bright")["labels"].astype(np.int32)
            t_thr += time.perf_counter() - t
            for name, lab_f in (("model", found), ("threshold", thr)):
                s = score(lab, lab_f)
                for key in ("f1", "count_error", "diameter_error", "merged", "split", "truth"):
                    rows[(layout, name)][key].append(getattr(s, key))
    n_img = len(LAYOUTS) * args.n
    out = [f"# SEM 颗粒：模型 vs 阈值路线（合成测试图，每种布局 {args.n} 张，{args.size}×{args.size}）", "",
           f"模型：`{Path(args.model).name}`；阈值路线的极性按真值给出（对它有利）。", "",
           "| 布局 | 方法 | F1 | 计数误差 | 直径误差（中位） | 合并 / 图 | 拆分 / 图 |", "| :-- | :-- | --: | --: | --: | --: | --: |"]  # fmt: skip
    for layout in LAYOUTS:
        for name in ("model", "threshold"):
            r = rows[(layout, name)]
            out.append(f"| {layout} | {'模型' if name == 'model' else '阈值'} | {np.mean(r['f1']):.3f} | {np.mean(r['count_error']):+.1%} | "
                       f"{np.mean(r['diameter_error']):.1%} | {np.mean(r['merged']):.1f} | {np.mean(r['split']):.1f} |")  # fmt: skip
    allm = [x for lay in LAYOUTS for x in rows[(lay, "model")]["f1"]]
    allt = [x for lay in LAYOUTS for x in rows[(lay, "threshold")]["f1"]]
    out += ["", f"全部：模型 F1 {np.mean(allm):.3f}，阈值 {np.mean(allt):.3f}。"
            f"每张图 CPU 时间：模型 {t_model / n_img:.2f} s（含拆分），阈值 {t_thr / n_img:.2f} s。"]  # fmt: skip
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
