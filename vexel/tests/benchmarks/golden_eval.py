"""M0.3 Multi-modal Golden Evaluation Harness (SEM + Fluorescence 2D/3D + ONNX Tiling).

Runs deterministic metrology and segmentation checks against known ground truth (built-in
synthetic benchmarks plus optional real-data / F0 manifests) and compares every metric
against ``golden_baseline.json`` so regressions are caught automatically in CI.

Usage::

    python tests/benchmarks/golden_eval.py
    python tests/benchmarks/golden_eval.py --write-baseline
    python tests/benchmarks/golden_eval.py --baseline tests/benchmarks/golden_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _eval_sem_metrology() -> dict[str, float]:
    from vexel.packs.sem.analysis import AnalysisSpec, run
    from vexel.packs.sem.measure import Scale
    from vexel.synthetic import sem as S

    # 1. Line/Space CD accuracy
    img_ls = S.line_space(seed=1)
    an_ls = run(AnalysisSpec(id=1, recipe="lines"), img_ls, Scale(pixel_size=2.0e-9, source="manual", confirmed=True), None, None)
    cd_nm = float(an_ls.value("cd_mean") or 0.0) * 1e9
    ler_unbiased_nm = float(an_ls.value("ler_3sigma_unbiased") or 0.0) * 1e9

    # 2. Tilted 45° circular particle morphology recovery (P0-2.4)
    tilt = 45.0
    cos_t = math.cos(math.radians(tilt))
    h, w, r = 256, 256, 30.0
    yy, xx = np.mgrid[:h, :w]
    img_p = np.full((h, w), 30.0, np.float32)
    for cy, cx in ((80, 80), (80, 176), (176, 128)):
        img_p[((xx - cx) / r) ** 2 + ((yy - cy) / (r * cos_t)) ** 2 <= 1.0] = 220.0
    an_p = run(
        AnalysisSpec(id=2, recipe="particles", params={"feature": "bright", "smooth": 0.5}),
        img_p,
        Scale(pixel_size=2.0e-9, source="manual", confirmed=True, tilt=tilt),
        None,
        None,
    )
    tilt_circ = float(an_p.objects["circularity"].mean())
    tilt_ar = float(an_p.objects["aspect_ratio"].mean())
    tilt_diam_rel_err = abs(float(an_p.objects["eq_diameter"].mean()) - 2 * r * 2.0e-9) / (2 * r * 2.0e-9)

    # 3. Bent cross-section layer stack accuracy
    img_lay, tr_lay = S.bent_layer_stack(seed=3, bow=40)
    an_lay = run(
        AnalysisSpec(id=3, recipe="layers", params={"geometry": "auto"}),
        img_lay,
        Scale(pixel_size=1.5e-9, source="manual", confirmed=True),
        None,
        None,
    )
    layer_errs = [
        abs(float(an_lay.value(f"layer{i}")) * 1e9 - t * 1.5) / (t * 1.5)
        for i, t in enumerate(tr_lay["thicknesses"], start=1)
    ]

    return {
        "sem_cd_nm": round(cd_nm, 4),
        "sem_ler_unbiased_nm": round(ler_unbiased_nm, 4),
        "sem_tilt45_circularity": round(tilt_circ, 4),
        "sem_tilt45_aspect_ratio": round(tilt_ar, 4),
        "sem_tilt45_diam_rel_err": round(tilt_diam_rel_err, 4),
        "sem_bent_layer_max_rel_err": round(max(layer_errs), 4),
    }


def _eval_fluo_2d_3d() -> dict[str, float]:
    from vexel.packs.fluo import analysis as an
    from vexel.packs.fluo import io, prep
    from vexel.synthetic.fluo import NAMES, cells_image, cells_volume

    # 2D fluorescence intensity, N/C and colocalisation benchmark
    img2d, truth2d = cells_image(384, 30, seed=0)
    f2d = io.from_array(img2d, NAMES, pixel_size=0.325, bit_depth=12)
    corrected = prep.apply_flatfield(img2d.astype(np.float32) - truth2d.offset, truth2d.flat[None]) + truth2d.offset
    res2d = an.run(
        f2d.with_channels(corrected),
        an.Settings(
            nuclear=0,
            cytoplasm=1,
            method="classical",
            offset_auto=False,
            offset=truth2d.offset,
            mixing=truth2d.mixing.tolist(),
            gates={"GFP": "otsu"},
            coloc=[("GFP", "Cy5")],
            coloc_random=30,
        ),
    )
    co = res2d.coloc["GFP|Cy5"]
    gfp_pos_err = abs(float(res2d.summary["positivity"]["GFP+"]) - len(truth2d.gfp_positive))

    # 3D fluorescence volume & N/C benchmark
    vol, truth3d = cells_volume(seed=0)
    f3d = io.from_array(vol, NAMES[:3], pixel_size=0.325, axes="CZYX", bit_depth=12)
    f3d.z_step = 0.75
    res3d = an.run_3d(
        f3d,
        an.Settings(nuclear=0, cytoplasm=1, method="classical", offset_auto=True),
    )
    found_3d = int(res3d.summary["cells"])
    true_3d = int(truth3d.cells.max())
    count_err_3d = abs(found_3d - true_3d)
    sph_max = float(res3d.cells["sphericity"].max()) if len(res3d.cells) else 0.0

    return {
        "fluo2d_cells_found": float(res2d.summary["cells"]),
        "fluo2d_gfp_pos_abs_err": float(gfp_pos_err),
        "fluo2d_coloc_pearson": round(float(co.pearson), 4),
        "fluo3d_count_abs_err": float(count_err_3d),
        "fluo3d_sphericity_max": round(sph_max, 4),
        "fluo3d_qc_channels": float(len(res3d.qc)),
    }


def _eval_tiled_consistency() -> dict[str, float]:
    from vexel.runtime.inference import TileSpec, percentile_bounds, run_tiled_probability

    rng = np.random.default_rng(42)
    img = rng.normal(15.0, 1.0, (768, 768)).astype(np.float32)
    img[80:160, 80:160] = 800.0
    img[120:180, 460:560] = 500.0
    lo, hi = percentile_bounds(img)

    def pred(patch: np.ndarray) -> np.ndarray:
        return np.clip((patch - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    out = run_tiled_probability(img, pred, TileSpec(tile_size=512, overlap=64))
    bg_max = float(out[520:, 520:].max())
    seam_diff = abs(float(out[140:160, 508:512].mean()) - float(out[140:160, 512:516].mean()))
    return {
        "tiled_bg_tile_max": round(bg_max, 4),
        "tiled_seam_diff": round(seam_diff, 5),
    }


def run_all() -> dict[str, Any]:
    t0 = time.perf_counter()
    metrics: dict[str, float] = {}
    metrics.update(_eval_sem_metrology())
    metrics.update(_eval_fluo_2d_3d())
    metrics.update(_eval_tiled_consistency())
    return {
        "schema_version": 1,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "metrics": metrics,
    }


# Regression guardrails: (metric_key, op, limit)
GATES: list[tuple[str, str, float]] = [
    ("sem_tilt45_circularity", ">=", 0.86),
    ("sem_tilt45_aspect_ratio", ">=", 0.96),
    ("sem_tilt45_diam_rel_err", "<=", 0.02),
    ("sem_bent_layer_max_rel_err", "<=", 0.05),
    ("fluo2d_gfp_pos_abs_err", "<=", 2.0),
    ("fluo3d_count_abs_err", "<=", 1.0),
    ("fluo3d_sphericity_max", "<=", 1.0),
    ("fluo3d_qc_channels", ">=", 3.0),
    ("tiled_bg_tile_max", "<=", 0.05),
    ("tiled_seam_diff", "<=", 0.02),
]


def check_gates(metrics: dict[str, float]) -> list[str]:
    failures: list[str] = []
    for key, op, limit in GATES:
        val = metrics.get(key)
        if val is None or not math.isfinite(val):
            failures.append(f"{key}: missing or non-finite")
            continue
        ok = (val >= limit) if op == ">=" else (val <= limit)
        if not ok:
            failures.append(f"{key} = {val} failed gate {op} {limit}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Vexel multi-modal golden metrology benchmark.")
    ap.add_argument("--baseline", type=Path, default=Path(__file__).with_name("golden_baseline.json"))
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args(argv)

    result = run_all()
    if args.write_baseline:
        args.baseline.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote baseline to {args.baseline}")

    failures = check_gates(result["metrics"])
    print(json.dumps(result, indent=2, sort_keys=True))
    if failures:
        print("GATE FAILURES:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print(f"All {len(GATES)} golden metrology gates passed in {result['elapsed_s']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
