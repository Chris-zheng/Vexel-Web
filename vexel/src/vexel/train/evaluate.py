"""``vexel eval``: the classical method and particle models on the same fixed test data
(docs/plan_next_phase.md P6 with Q3).

The test data is the training set's test images (``vexel.train.trainset``), or every sample of a
training bundle. Each method gets one row: object F1 / precision / recall (IoU >= 0.5), count
error, median diameter error of matched objects, mean IoU of the matches, foreground pixel IoU and,
for a model with classes, class accuracy. Particles nobody reviewed are left out
(``annotate.evaluate`` with ``ignore``). Rows can be written into a model's card (``lineage.eval``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

KEYS = ("f1", "precision", "recall", "count_error", "diameter_error", "mean_iou", "pixel_iou")


def pixel_iou(pred: np.ndarray, truth: np.ndarray, ignore: list[int] | None = None) -> tuple[int, int]:
    """(intersection, union) of the foreground, pixels of ignored truth particles left out."""
    keep = ~np.isin(truth, list(ignore)) if ignore else np.ones(truth.shape, bool)
    p, t = (pred > 0) & keep, (truth > 0) & keep
    return int((p & t).sum()), int((p | t).sum())


def score(methods: dict[str, Callable[[Any, int], np.ndarray]], test: list[Any], head: str = "particles",
          classes: dict[str, Callable[[Any, np.ndarray], np.ndarray | None]] | None = None) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Each method (name -> f(sample, index) -> labels) on the test samples, pooled over them."""
    from vexel.core.instances import evaluate

    out = {}
    for name, f in methods.items():
        tp_w = n_obj = n_found = inter = union = right = total = 0
        sums = {k: 0.0 for k in ("precision", "recall", "mean_iou", "diameter_error")}
        for i, smp in enumerate(test):
            truth = smp.labels[head]
            ign = (smp.ignore or {}).get(head, [])
            pred = np.asarray(f(smp, i), np.int32)
            r = evaluate(pred, truth, ignore=ign)
            w = max(1, r["objects"])
            for k in sums:
                sums[k] += r[k] * w
            tp_w += w
            n_obj += r["objects"]
            n_found += r["found"]
            a, b = pixel_iou(pred, truth, ign)
            inter, union = inter + a, union + b
            cm = smp.classes.get(head) if smp.classes else None
            if cm is not None and classes and name in classes:
                found_cls = classes[name](smp, pred)
                if found_cls is not None:
                    ra, ta = _class_hits(truth, cm, pred, found_cls)
                    right, total = right + ra, total + ta
        row = {k: v / max(tp_w, 1) for k, v in sums.items()}
        p, rc = row["precision"], row["recall"]
        row["f1"] = 2 * p * rc / (p + rc) if p + rc else 0.0
        row["count_error"] = (n_found - n_obj) / n_obj if n_obj else 0.0
        row["pixel_iou"] = inter / union if union else 1.0
        row["objects"], row["found"], row["samples"] = n_obj, n_found, len(test)
        if total:
            row["class_accuracy"] = right / total
        out[name] = row
    return out


def class_hits(truth: Any, cmap: Any, found: Any, found_cls: Any) -> tuple[int, int]:
    """(outlined particles of a known class whose found particle (IoU >= 0.5) has that class,
    outlined particles of a known class)."""
    right = total = 0
    for t in np.unique(truth[truth > 0]):
        obj = truth == t
        cls = cmap[obj]
        if not (cls > 0).any():
            continue
        c = int(np.bincount(cls[cls > 0]).argmax())
        total += 1
        f = int(np.bincount(found[obj]).argmax())
        if f and ((found == f) & obj).sum() / ((found == f) | obj).sum() >= 0.5 and int(found_cls[f]) == c:
            right += 1
    return right, total


_class_hits = class_hits


def model_instances(model: Any, image: Any, *, tta: bool | None = None, pixel_size: float | None = None) -> np.ndarray:
    """``model.instances(image, 0)``, with flip averaging and resampling when the model offers them
    (``model_store.OnnxInstances``; other models are called plainly)."""
    import inspect

    a = np.asarray(image, np.float32)
    try:
        params = inspect.signature(model.instances).parameters
    except (TypeError, ValueError):
        params = {}
    kw = {k: v for k, v in (("tta", tta), ("pixel_size", pixel_size)) if k in params and v is not None}
    return model.instances(a, 0, **kw)


def methods_for(refs: list[str], classical: list[np.ndarray] | None, tta: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """(methods, class methods) for ``score``: "经典方法" from the given labels, then each model."""
    from vexel.plugins import load_model
    from vexel.runtime.instances import image_levels

    methods: dict[str, Any] = {}
    cls: dict[str, Any] = {}
    if classical is not None:
        methods["经典方法"] = lambda s, i: classical[i]
    for ref in refs:
        m = load_model(ref)

        def run(s: Any, i: int, m: Any = m) -> np.ndarray:
            with image_levels(s.levels):
                return model_instances(m, s.image, tta=tta, pixel_size=s.pixel_size)

        methods[ref] = run
        if getattr(m, "classes", None):
            def kinds(s: Any, pred: np.ndarray, m: Any = m) -> Any:
                with image_levels(s.levels):
                    return m.instance_classes(np.asarray(s.image, np.float32), pred, pixel_size=s.pixel_size)

            cls[ref] = kinds
    return methods, cls


def table(rows: dict[str, dict[str, Any]]) -> str:
    """The rows as a plain-text table."""
    head = ["方法", "F1", "精确率", "召回率", "计数误差", "直径误差", "匹配IoU", "像素IoU", "类别正确率", "对象"]
    lines = [head]
    for name, r in rows.items():
        acc = f"{r['class_accuracy']:.0%}" if "class_accuracy" in r else "-"
        lines.append([name, f"{r['f1']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['count_error']:+.1%}",
                      f"{r['diameter_error']:.1%}", f"{r['mean_iou']:.3f}", f"{r['pixel_iou']:.3f}", acc, str(r["objects"])])  # fmt: skip
    widths = [max(len(str(row[c])) for row in lines) for c in range(len(head))]
    return "\n".join("  ".join(str(v).ljust(w) for v, w in zip(row, widths)) for row in lines)


__all__ = ["KEYS", "class_hits", "model_instances", "methods_for", "pixel_iou", "score", "table"]
