"""Score the particle methods on real images whose particles were outlined by hand.

``run`` also takes a training bundle (.zip) exported from the SEM window (File → export
training bundle): the regions whose particles were corrected or marked checked.

The SEM test set (docs/sem_segmentation_review.md, proposal 6): a folder of micrographs and,
for each, an instance label image with the same stem (0 background, 1..n particles; PNG or
TIFF), e.g. ``images/a.tif`` + ``labels/a.png`` - the layout of EMPS (``images/`` +
``segmaps/``) works as it is. Every method runs on every image (the data bar left out when
the calibration finds one), and each result is matched to the outlines: F1 at IoU 0.5, the
mean IoU of the matches and the median diameter error; also which method the appearance
check recommends and how far it is from the best one on that image. With ``consensus`` also the
window's own candidates (``packs.sem.consensus``: each 颗粒 method adjusted to the image, both
polarities, the model) and the one consensus selection picks among them, so the selection is
scored as the window would make it (no size limit taken from the outlines).

Nothing leaves the computer; the images are never copied into the results.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

IMAGE_EXT = (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")
LABEL_DIRS = ("labels", "segmaps", "masks")


@dataclass
class ImageScore:
    name: str
    particles: int
    diameter: float  # median of the outlined particles, pixels
    appearance: str
    recommended: str | None
    scores: dict[str, dict[str, float]] = field(default_factory=dict)  # method -> f1, mean_iou, diameter_error, seconds
    window: dict[str, dict[str, float]] = field(default_factory=dict)  # consensus: the window's candidates -> f1, mean_iou, score, seconds
    consensus: str | None = None  # the candidate consensus selection picked (a key of ``window``)

    @property
    def best(self) -> str:
        return max(self.scores, key=lambda k: self.scores[k]["f1"])


def pairs(folder: str | Path, labels: str | None = None) -> list[tuple[Path, Path]]:
    """(image, labels) pairs: ``folder/images`` (or the folder itself) and the first of
    ``labels``, ``segmaps``, ``masks`` (or ``labels``) holding a file with the same stem."""
    root = Path(folder)
    img_dir = root / "images" if (root / "images").is_dir() else root
    lab_dirs = [root / labels] if labels else [root / d for d in LABEL_DIRS if (root / d).is_dir()]
    if not lab_dirs:
        raise FileNotFoundError(f"{root}: no labels folder ({', '.join(LABEL_DIRS)})")
    out = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        for d in lab_dirs:
            hits = [q for q in d.glob(p.stem + ".*") if q.suffix.lower() in IMAGE_EXT]
            if hits:
                out.append((p, hits[0]))
                break
    return out


def _read_labels(path: Path, shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    a = np.asarray(Image.open(path))
    if a.ndim == 3:  # a colour-coded label image: each colour one particle
        flat = a[..., :3].reshape(-1, 3).astype(np.int64)
        key = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
        _, inv = np.unique(key, return_inverse=True)
        a = inv.reshape(a.shape[:2])
        bg = np.bincount(a.ravel()).argmax()  # the background is the commonest colour
        a = np.where(a == bg, 0, a + 1)
    if a.shape != shape and a.T.shape == shape:
        a = a.T
    if a.shape != shape:
        raise ValueError(f"{path.name}: labels {a.shape} do not match the image {shape}")
    return np.unique(a, return_inverse=True)[1].reshape(a.shape).astype(np.int32)


def _items(source: str | Path, labels: str | None, use_ocr: bool):
    """(name, image, truth) of each outlined image: a folder (``pairs``; the data bar cut off
    when the calibration finds one), or a training bundle (.zip) exported from the SEM window -
    each corrected or checked measurement's region and its outlines."""
    from vexel.packs.sem import calibrate as C

    src = Path(source)
    if src.suffix.lower() == ".zip":
        from vexel.train.bundle import read

        b = read(src, task="sem_particles")
        for i, smp in enumerate(b.samples, 1):
            img = np.asarray(smp.image, np.float32)
            img = img[..., :3].mean(-1) if img.ndim == 3 else img
            lab = np.asarray(smp.labels["particles"], np.int32)
            yield (smp.note.split(" A")[0] or f"sample {i}") + f" #{i}", img, lab
        return
    for img_path, lab_path in pairs(src, labels):
        img = np.asarray(C.load_image(img_path), np.float32)
        if img.ndim == 3:
            img = img[..., :3].mean(-1)
        truth = _read_labels(lab_path, img.shape)
        crop = None
        try:
            cal = C.for_file(img_path, use_ocr=use_ocr)
            crop = cal.crop_rows if cal.crop_rows and cal.crop_rows < img.shape[0] else None
        except Exception:  # noqa: BLE001 - an image without a data bar or metadata
            pass
        if crop:
            img, truth = img[:crop], truth[:crop]
            truth = np.unique(truth, return_inverse=True)[1].reshape(truth.shape).astype(np.int32)
        yield img_path.name, img, truth


def methods(min_d: float, *, model: str | None = None, sam: Any = None) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    from vexel.packs.sem.objects import particles
    from vexel.packs.sem.segment import edge_labels, rim_labels
    from vexel.packs.sem.spheres import spheres_labels

    out: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "颗粒·亮": lambda a: particles(a, feature="bright", min_diameter=min_d)["labels"],
        "颗粒·暗": lambda a: particles(a, feature="dark", min_diameter=min_d)["labels"],
        "叠压晶体·亮": lambda a: edge_labels(a, feature="bright", min_diameter=min_d),
        "叠压晶体·暗": lambda a: edge_labels(a, feature="dark", min_diameter=min_d),
        "环形·亮边": lambda a: rim_labels(a, polarity="bright_rim", min_diameter=min_d)[0],
        "环形·暗边": lambda a: rim_labels(a, polarity="dark_rim", min_diameter=min_d)[0],
        "球形颗粒": lambda a: spheres_labels(a, min_diameter=max(8.0, min_d), max_diameter=max(64.0, 8 * min_d))[0],
    }
    if model:
        from vexel.plugins import load_model

        m = load_model(model)
        out[f"模型 {model}"] = lambda a: m.instances(np.asarray(a, np.float32), 0)
    return out


RECOMMENDED = {("particles", "bright"): "颗粒·亮", ("particles", "dark"): "颗粒·暗", ("particles_edge", "bright"): "叠压晶体·亮",
               ("particles_edge", "dark"): "叠压晶体·暗", ("particles_rim", "bright_rim"): "环形·亮边", ("particles_rim", "dark_rim"): "环形·暗边"}  # fmt: skip


def run(folder: str | Path, *, labels: str | None = None, model: str | None = None, sam: bool = False, edge_rule: bool = False,
        use_ocr: bool = False, consensus: bool = False, log: Callable[[str], None] = print) -> list[ImageScore]:  # fmt: skip
    """Score every method on every outlined image in ``folder``. ``sam``: also each method's
    result refined by the imported SAM; ``edge_rule``: also with the outer-edge rule;
    ``consensus``: also the window's candidates and the consensus pick among them."""
    from vexel.packs.sem.annotate import evaluate
    from vexel.packs.sem.appearance import appearance, recommendation

    sam_model = None
    if sam:
        from vexel.runtime.prompt import load

        sam_model = load()
        if sam_model is None:
            log("没有导入 Segment Anything：不比较 SAM 精修")
    out: list[ImageScore] = []
    for name_, img, truth in _items(folder, labels, use_ocr):
        img_path = Path(name_)
        n = int(truth.max())
        if n == 0:
            log(f"{img_path.name}: 没有圈出的颗粒，跳过")
            continue
        areas = np.bincount(truth.ravel())[1:]
        d = float(np.median(2 * np.sqrt(areas[areas > 0] / math.pi)))
        app = appearance(img)
        rec = recommendation(app)
        pick = None
        if rec is not None:
            key, params, _why = rec
            pick = RECOMMENDED.get((key, params.get("rim_polarity") or params.get("feature", "bright")))
        sc = ImageScore(img_path.name, n, d, app.kind, pick)
        for name, fn in methods(max(4.0, 0.35 * d), model=model).items():
            t = time.monotonic()
            try:
                found = fn(img)
            except Exception as e:  # noqa: BLE001 - one method failing does not stop the others
                log(f"{img_path.name} {name}: {e}")
                found = np.zeros_like(truth)
            variants = {name: (found, time.monotonic() - t)}
            if sam_model is not None and found.max():
                from vexel.packs.sem.refine import refine

                r = refine(sam_model, img, found)
                variants[name + " + SAM"] = (r.labels, variants[name][1] + r.seconds)
            if edge_rule and found.max():
                from vexel.packs.sem.edges import outer_edge

                feature = "dark" if name.endswith("暗") or name.endswith("暗边") else "bright"
                for k, (lab_v, s) in list(variants.items()):
                    t2 = time.monotonic()
                    variants[k + " + 外缘规则"] = (outer_edge(img, lab_v, feature=feature)[0], s + time.monotonic() - t2)
            for k, (lab_v, s) in variants.items():
                e = evaluate(lab_v, truth)
                sc.scores[k] = {"f1": round(e["f1"], 4), "mean_iou": round(e["mean_iou"], 4), "diameter_error": round(e["diameter_error"], 4),
                                "seconds": round(s, 2)}  # fmt: skip
        if consensus:
            from vexel.packs.sem.consensus import choose

            for c in choose(img, model=model):
                e = evaluate(c.labels, truth)
                sc.window[c.label] = {"f1": round(e["f1"], 4), "mean_iou": round(e["mean_iou"], 4), "score": c.score, "seconds": round(c.seconds, 2)}
                sc.consensus = sc.consensus or c.label
        out.append(sc)
        b = sc.best
        log(f"{img_path.name}: {n} 个颗粒，外观 {app.name}，推荐 {pick or '—'}"
            + (f"（F1 {sc.scores[pick]['f1']:.2f}）" if pick else "") + f"，最好 {b}（F1 {sc.scores[b]['f1']:.2f}）"
            + (f"，一致性挑选 {sc.consensus}（F1 {sc.window[sc.consensus]['f1']:.2f}）" if sc.consensus else ""))  # fmt: skip
    return out


def summary(scores: list[ImageScore]) -> dict[str, Any]:
    """Per method: mean F1, mean IoU, median diameter error over the images; and the
    recommendation's record (within 0.05 of the best method's F1)."""
    if not scores:
        return {"images": 0}
    names = sorted({k for s in scores for k in s.scores})
    per = {}
    for k in names:
        v = [s.scores[k] for s in scores if k in s.scores]
        per[k] = {"f1": float(np.mean([x["f1"] for x in v])), "mean_iou": float(np.mean([x["mean_iou"] for x in v])),
                  "diameter_error": float(np.median([x["diameter_error"] for x in v])), "images": len(v)}  # fmt: skip
    rec = [s for s in scores if s.recommended]
    plain = lambda s: {k: v for k, v in s.scores.items() if "+" not in k}  # noqa: E731 - the methods as they are
    close = [max(x["f1"] for x in plain(s).values()) - s.scores[s.recommended]["f1"] <= 0.05 for s in rec]
    out = {"images": len(scores), "particles": int(sum(s.particles for s in scores)), "methods": per,
           "recommended": {"images": len(rec), "within_0.05_of_best": float(np.mean(close)) if close else None,
                           "f1": float(np.mean([s.scores[s.recommended]["f1"] for s in rec])) if rec else None}}  # fmt: skip
    con = [s for s in scores if s.window]
    if con:
        def sel(group: list[ImageScore]) -> dict[str, Any]:
            got = [s.window[s.consensus]["f1"] if s.consensus else 0.0 for s in group]
            top = [max(v["f1"] for v in s.window.values()) for s in group]
            return {"images": len(group), "f1": float(np.mean(got)), "best_candidate_f1": float(np.mean(top)),
                    "within_0.05_of_best": float(np.mean([t - g <= 0.05 for g, t in zip(got, top)])),
                    "seconds": float(np.mean([sum(v["seconds"] for v in s.window.values()) for s in group]))}  # fmt: skip

        many = [s for s in con if s.particles > 5]
        out["consensus"] = sel(con) | ({"more_than_5_particles": sel(many)} if many else {})
    return out


def write(scores: list[ImageScore], path: str | Path) -> None:
    Path(path).write_text(json.dumps({"summary": summary(scores), "images": [asdict(s) for s in scores]}, ensure_ascii=False, indent=1),
                          encoding="utf-8")  # fmt: skip


__all__ = ["ImageScore", "methods", "pairs", "run", "summary", "write"]
