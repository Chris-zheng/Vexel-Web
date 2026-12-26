"""Every ready-made SEM method on the kind of sample it is for, as the window runs it (the preset
with its settings fitted to the image, ``packs.sem.adapt``): the share of images whose main
numbers are within tolerance of the known geometry (docs/audit_default_methods.md).

Synthetic images with exact geometry, each clean and degraded (noise, uneven brightness, scan
stripes). Particles on real images with outlined truth: ``vexel sem benchmark``.

    python scripts/audit_sem_methods.py [--seeds 6] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

Case = tuple[np.ndarray, dict[str, tuple[float, float]]]  # image, {summary key: (truth, allowed relative error)}


def degrade(img: np.ndarray, seed: int, level: float) -> np.ndarray:
    from vexel.synthetic import sem as S

    lo, hi = np.percentile(img, (1, 99))
    a = (np.asarray(img, float) - lo) / max(hi - lo, 1e-9)
    if level:
        a = S.add_stripes(S.add_gradient(a, 0.3 * level), 0.05 * level, seed=seed)
        a = S.add_noise(a, 0.08 * level, seed=seed + 1)
    return (a * 160 + 40).astype(np.float32)


def lines(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.rough_lines(rows=300, cols=500, seed=s, edge_peaks=s % 2 == 1)
    cd = float(np.mean([np.mean(ln["right"] - ln["left"]) for ln in t["lines"]]))
    return img, {"lines": (len(t["lines"]), 0.05), "cd_mean": (cd, 0.05), "pitch": (t["pitch"], 0.02)}


def holes(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.hole_array(seed=s, sd=0.8, rim=s % 2 == 1)
    return img, {"holes": (len(t["holes"]), 0.05), "diameter_mean": (float(np.mean([d for *_, d in t["holes"]])), 0.05)}


def particles(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.particle_field(seed=s, touching=0.2 * (s % 2))
    return img, {"found": (len(t["particles"]), 0.1), "diameter_mean": (float(np.mean([d for *_, d in t["particles"]])), 0.05)}


def rim(s: int) -> Case:
    from test_sem_segment import _rings

    img, rings, _w = _rings("bright_rim" if s % 2 else "dark_rim", seed=s)
    return img, {"found": (len(rings), 0.1), "diameter_mean": (float(np.mean([2 * r for *_, r in rings])), 0.1)}


def _labels(labels: np.ndarray) -> dict[str, tuple[float, float]]:
    area = np.bincount(labels.ravel())[1:]
    return {"found": (int((area > 0).sum()), 0.12), "diameter_mean": (float(np.mean(2 * np.sqrt(area[area > 0] / math.pi))), 0.1)}


def spheres(s: int) -> Case:
    from test_sem_spheres import cages

    img, t = cages(seed=s)
    return img, _labels(t)


def edge(s: int) -> Case:
    from vexel.synthetic.particles import sample

    img, lab, _spec = sample(512, 40 + s, layout="agglomerate", dark_fraction=0.0)
    return img, _labels(lab)


def pores(s: int) -> Case:
    from scipy import ndimage as ndi

    from vexel.synthetic import sem as S

    rng = np.random.default_rng(s)
    cov = S._disks(300, 400, [(float(rng.uniform(0, 400)), float(rng.uniform(0, 300)), float(rng.uniform(6, 14))) for _ in range(40)])
    return ndi.gaussian_filter(0.8 - 0.6 * cov, 0.8), {"porosity": (float(cov.mean()), 0.08)}


def fibres(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.fibre_mat((400, 400), n=8, diameter=(8, 14), seed=s, edge=0.2 * (s % 2))
    return img, {"diameter_mean": (float(np.mean([f["diameter"] for f in t])), 0.1)}


def traces(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.pcb_board(seed=s, nets=8, clearance=4.0)
    return img, {"nets": (len(t["nets"]), 0.1), "coverage": (t["coverage"], 0.05), "clearance_min": (t["clearance_min"], 0.15)}


def layers(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.layer_stack(seed=s)
    return img, {f"layer{i}": (v, 0.03) for i, v in enumerate(t["thicknesses"], 1)}


def layers_curved(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.bent_layer_stack(seed=s, bow=20 + 6 * s, tilt=2)
    return img, {f"layer{i}": (v, 0.03) for i, v in enumerate(t["thicknesses"], 1)}


def profile(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.xsection_feature(angle=82.0 + 2 * s, seed=s)
    return img, {"height": (t["height"], 0.03), "width_middle": (t["width_middle"], 0.05)}


def nested(s: int) -> Case:
    from vexel.synthetic import sem as S

    img, t = S.nested_cells(layout="tissue", rows=600, cols=700, n=30, seed=s)
    return img, {"parents": (len(t["cells"]), 0.1), "ratio_mean": (float(np.mean([c["ratio"] for c in t["cells"]])), 0.1)}


def nested_cell(s: int) -> Case:
    from test_sem_segment import _cell

    img, area, nuc = _cell(seed=s)
    return img, {"parents": (1, 0.0), "ratio_mean": (nuc / area, 0.15)}


def tip(s: int) -> Case:
    from vexel.synthetic import sem as S

    r = 8.0 + 5 * s
    return S.tip(radius=r, half_angle=10 + s, seed=s)[0], {"radius": (r, 0.1), "cone_angle": (2 * (10 + s), 0.05)}


CASES: dict[str, Callable[[int], Case]] = {"lines": lines, "holes": holes, "particles": particles, "particles_edge": edge, "particles_rim": rim,
         "particles_spheres": spheres, "pores": pores, "fibres": fibres, "traces": traces, "layers": layers, "layers_curved": layers_curved,
         "profile": profile, "nested": nested, "nested_cell": nested_cell, "tip": tip}  # fmt: skip
LEVELS = {"clean": 0.0, "degraded": 1.0}


def measure(key: str, seed: int, level: str) -> dict:
    """One image through the preset: relative errors of its main numbers."""
    from vexel.packs.sem.adapt import adapt
    from vexel.packs.sem.analysis import PRESETS, AnalysisSpec, run
    from vexel.packs.sem.measure import Scale

    img, truth = CASES[key](seed)
    img = degrade(img, seed, LEVELS[level])
    pr = adapt(PRESETS[key], img).preset
    an = run(AnalysisSpec(id=1, recipe=pr.recipe, params=dict(pr.params), prep=pr.steps(), preset=pr.key), img, Scale(pixel_size=1.0, source="manual", confirmed=True))
    out: dict = {"key": key, "seed": seed, "level": level, "error": an.error, "off": {}, "warnings": list(an.warnings or [])}
    values = {k: v for k, _l, v, _u in an.summary} if not an.error else {}
    if "particles" in values:
        values["found"] = (values.get("particles") or 0) + (values.get("at_border") or 0)
    for k, (want, tol) in truth.items():
        got = values.get(k)
        out["off"][k] = [None if got is None else round(float(got) / want - 1, 4), tol]
    out["ok"] = all(e is not None and abs(e) <= tol for e, tol in out["off"].values())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--only", action="append")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    jobs = [(k, s, lv) for k in (a.only or CASES) for lv in LEVELS for s in range(1, a.seeds + 1)]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(measure, *zip(*jobs)))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"{'method':18s} {'clean':>6s} {'degr.':>6s}  median |error| of each number, clean / degraded")
    for k in a.only or CASES:
        mine = {lv: [r for r in rows if r["key"] == k and r["level"] == lv] for lv in LEVELS}
        ok = [f"{sum(r['ok'] for r in v)}/{len(v)}" for v in mine.values()]
        errs = []
        for q in mine["clean"][0]["off"]:
            m = [[abs(r["off"][q][0]) for r in v if r["off"][q][0] is not None] for v in mine.values()]
            errs.append(f"{q} " + " / ".join(f"{np.median(x):.1%}" if x else "none" for x in m))
        why = sorted({r["error"][:60] for v in mine.values() for r in v if r["error"]})
        print(f"{k:18s} {ok[0]:>6s} {ok[1]:>6s}  " + "; ".join(errs) + (f"  ! {why}" if why else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
