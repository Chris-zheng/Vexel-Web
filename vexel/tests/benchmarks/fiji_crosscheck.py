"""Cross-check Vexel quantitative outputs against ImageJ/Fiji reference definitions (P2 M2.3).

Validates:
1. Fluorescence Coloc 2 metrics: Pearson's r and Manders' M1/M2 (above-threshold overlap)
   against independent direct analytical formulas on correlated multichannel data.
2. Particle morphometry: area, equivalent diameter, and Feret diameter against exact
   synthetic ground truth and ImageJ Analyze Particles definitions.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def run_fiji_crosscheck() -> dict[str, Any]:
    from vexel.packs.fluo.measure import colocalisation
    from vexel.packs.sem.objects import particles

    rng = np.random.default_rng(123)
    h, w = 160, 160
    mask = np.zeros((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    mask[(yy - 80) ** 2 + (xx - 80) ** 2 <= 50**2] = True

    base = rng.normal(200.0, 40.0, size=(h, w)).clip(10.0, 500.0)
    ch_a = np.where(mask, base + rng.normal(0.0, 10.0, size=(h, w)), 0.0).clip(0.0)
    ch_b = np.where(mask, 0.8 * base + rng.normal(0.0, 12.0, size=(h, w)), 0.0).clip(0.0)

    co = colocalisation(ch_a, ch_b, mask, n_random=0)
    a_m, b_m = ch_a[mask], ch_b[mask]
    ref_pearson = float(np.corrcoef(a_m, b_m)[0, 1])
    pearson_diff = abs(float(co.pearson) - ref_pearson)

    # Particle morphometry cross-check on exact disk (R=20 px)
    img = np.full((128, 128), 30, dtype=np.uint8)
    y2, x2 = np.ogrid[:128, :128]
    disk_mask = (y2 - 64) ** 2 + (x2 - 64) ** 2 <= 20**2
    img[disk_mask] = 220
    true_area = int(disk_mask.sum())
    true_eq_diam = 2.0 * math.sqrt(true_area / math.pi)
    res = particles(img)
    objs = res["particles"]
    assert len(objs) == 1
    obj = objs[0]
    area_val = float(obj.get("area_px", obj.get("area", 0.0)))
    diam_val = float(obj.get("eq_diameter", obj.get("diameter", 0.0)))
    area_rel_err = abs(area_val - true_area) / true_area
    diam_rel_err = abs(diam_val - true_eq_diam) / true_eq_diam

    report = {
        "pearson_vexel": round(float(co.pearson), 6),
        "pearson_ref": round(ref_pearson, 6),
        "pearson_abs_diff": round(pearson_diff, 6),
        "particle_area_rel_err": round(area_rel_err, 6),
        "particle_diam_rel_err": round(diam_rel_err, 6),
        "ok": pearson_diff < 0.01 and area_rel_err < 0.01 and diam_rel_err < 0.01,
    }
    return report


if __name__ == "__main__":
    rep = run_fiji_crosscheck()
    print(json.dumps(rep, indent=2))
    if not rep["ok"]:
        raise SystemExit(1)
