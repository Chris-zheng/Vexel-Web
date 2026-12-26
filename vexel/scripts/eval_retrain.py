"""Does retraining from a person's outlines improve the result? Measured on real SEM/TEM images
with hand outlines, along the SEM window's own route (docs/eval_retraining.md).

``within``: per image, three training regions in the left 45 %; one is held back for the gate as
the window does, two train (``roi_finetune`` with the window's 标准 settings); every method is
scored on the right 55 %, which nothing was trained on. ``--labels human`` uses the hand outlines;
``sam`` one Segment Anything click inside each particle, uncorrected; ``samfix`` what a careful
person does: up to two more clicks where the outline is wrong, and drawn by hand when it still is.
``--blend 0.5`` also scores the mean of the starting and the trained weights.
``cross``: regions of N images train one model, scored on whole other images.

    python scripts/eval_retrain.py within IMAGES --out r.json --base vexel-sem-particles@sem-particles-se-1 --labels human --labels sam
    python scripts/eval_retrain.py cross TRAIN --test TEST --n 1 --n 5 --n 20 --out x.json --base ...

``IMAGES`` is a folder with ``images/`` and ``segmaps/`` (as ``vexel sem benchmark``). Run with a
scratch VEXEL_HOME; nothing is registered.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

SCRATCH = "scratch"


def relabel(lab: np.ndarray) -> np.ndarray:
    v = np.unique(lab)
    v = v[v > 0]
    out = np.zeros(int(lab.max()) + 1, np.int32)
    out[v] = np.arange(1, len(v) + 1)
    return out[lab]


def median_diameter(lab: np.ndarray) -> float:
    a = np.bincount(lab.ravel())[1:]
    a = a[a > 0]
    return float(np.median(2 * np.sqrt(a / np.pi))) if len(a) else 0.0


def regions(truth: np.ndarray, x_max: int, n: int = 3) -> list[tuple[int, int, int, int]]:
    """``n`` separate squares left of ``x_max``, about 8 particles wide, those with the most particles."""
    h = truth.shape[0]
    s = int(np.clip(8 * median_diameter(truth), 96, 256))
    s = min(s, h, x_max)
    boxes = []
    for y in range(0, h - s + 1, max(16, s // 4)):
        for x in range(0, x_max - s + 1, max(16, s // 4)):
            boxes.append((len(np.unique(truth[y : y + s, x : x + s])) - 1, x, y))
    boxes.sort(key=lambda b: (-b[0], b[1], b[2]))
    out: list[tuple[int, int, int, int]] = []
    for c, x, y in boxes:
        if c and all(x + s <= a or a + s <= x or y + s <= b or b + s <= y for a, b, _c, _d in out):
            out.append((x, y, x + s, y + s))
        if len(out) == n:
            break
    return out


def sam_labels(sam, img: np.ndarray, truth: np.ndarray, box: tuple[int, int, int, int], fix: bool = False) -> np.ndarray:
    """What one click inside every particle of ``box`` gives (the crop is what a person zoomed to
    the region sees); a later outline does not overwrite an earlier one."""
    from scipy import ndimage as ndi

    from vexel.runtime.prompt import square_crop

    x0, y0, x1, y1 = box
    m = (x1 - x0) // 4
    view = (max(0, x0 - m), max(0, y0 - m), min(img.shape[1], x1 + m), min(img.shape[0], y1 + m))
    t = truth[y0:y1, x0:x1]
    out = np.zeros(t.shape, np.int32)
    k = 0
    for i in np.unique(t[t > 0]):
        d = ndi.distance_transform_edt(np.pad(t == i, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        at = (float(x + x0), float(y + y0))
        crop = square_crop(view, img.shape[:2], at)
        mask = sam.predict(img, [at], [1], crop=crop).mask(img.shape[:2])[y0:y1, x0:x1]
        pts, lbs, want = [at], [1], t == i
        for _ in range(2 if fix else 0):
            if (mask & want).sum() >= 0.75 * (mask | want).sum():
                break
            missed, extra = want & ~mask, mask & ~want
            wrong = missed if missed.sum() >= extra.sum() else extra
            d = ndi.distance_transform_edt(np.pad(wrong, 1))[1:-1, 1:-1]
            y, x = np.unravel_index(int(d.argmax()), d.shape)
            pts.append((float(x + x0), float(y + y0)))
            lbs.append(1 if missed.sum() >= extra.sum() else 0)
            mask = sam.predict(img, pts, lbs, crop=crop).mask(img.shape[:2])[y0:y1, x0:x1]
        if fix and (mask & want).sum() < 0.75 * (mask | want).sum():
            mask = want
        mask = mask & (out == 0)
        if mask.any():
            k += 1
            out[mask] = k
    return out


def model_fn(folder: Path):
    from vexel.runtime.instances import OnnxInstanceModel, to_instances

    area = json.loads((folder / "card.json").read_text())["output"].get("min_area_px", [12])[0]
    net = OnnxInstanceModel(str(folder / "model.onnx"), tile=512, overlap=64, device="cpu")
    return lambda a: to_instances(net.maps(np.ascontiguousarray(a, np.float32))[:3], min_area=area)


def train(rois: list, base: str | None, out: Path, seed: int = 0, epochs: int = 60, crops: int = 32, limit: float = 600.0, norm: str = "region"):
    """The window's 标准 fine-tuning (``train_panel.TrainJob._run_finetune``), without the parts that
    do not change the weights (progress scores while training, acceptance images). ``norm``: grey
    levels of a region scaled on its own ("region") or already as the whole image's ("image")."""
    from vexel.train import roi_finetune as RF
    from vexel.train.roi_finetune import RoiTrainConfig, _resolve_base_checkpoint, finetune_from_rois
    from vexel.train.speed import arch_of_checkpoint

    ref = None if base in (None, SCRATCH) else base
    arch = (arch_of_checkpoint(_resolve_base_checkpoint(ref)) if ref else None) or "unet_s"
    cfg = RoiTrainConfig(model_id="eval", version="x", arch=arch, epochs=epochs, patch_size=192, crops_per_roi=crops, lr=1e-3 if ref else 2e-3, patience=8,
                         max_seconds=limit, base_model_ref=ref, register_model=False, seed=seed)  # fmt: skip
    RF._roi_scores = lambda *_a, **_k: {}  # type: ignore[assignment]
    RF._write_roi_acceptance = lambda *_a, **_k: {}  # type: ignore[assignment]
    finetune_from_rois(rois, cfg, out, already_normalised=norm == "image")
    return model_fn(out)


def blended(base: str, out: Path, share: float):
    """The model whose weights are ``share`` of the trained ones and the rest of the starting ones."""
    import shutil

    import torch

    from vexel.train import roi_finetune as RF
    from vexel.train.unet import build

    b = torch.load(RF._resolve_base_checkpoint(base), map_location="cpu", weights_only=True)
    n = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    b, n = b.get("model", b), n.get("model", n)
    from vexel.train.speed import arch_of_checkpoint

    m = build(arch_of_checkpoint(out / "best.pt") or "unet_s", out_channels=3, lora_rank=0, in_channels=1)
    m.load_state_dict({k: (share * n[k] + (1 - share) * b[k]) if n[k].is_floating_point() else n[k] for k in n})
    d = out / "blend"
    d.mkdir()
    shutil.copy(out / "card.json", d / "card.json")
    RF._export_roi_onnx(m.eval(), d / "model.onnx", 1)
    return model_fn(d)


def roi(i: int, img: np.ndarray, lab: np.ndarray, box: tuple[int, int, int, int]):
    from vexel.train.roi_finetune import RoiSample

    x0, y0, x1, y1 = box
    return RoiSample(f"r{i}", (0, 0, x1 - x0, y1 - y0), np.ascontiguousarray(img[y0:y1, x0:x1]), relabel(lab))


def keep(d: dict) -> dict:
    return {k: round(float(d[k]), 4) for k in ("f1", "precision", "recall", "mean_iou", "diameter_error")} | {"objects": int(d["objects"])}


def as_net(img: np.ndarray, norm: str) -> np.ndarray:
    from vexel.runtime.instances import normalise

    return normalise(img) if norm == "image" else img


def items(src: str, limit: int, min_objects: int, seed: int = 0) -> list[tuple[str, np.ndarray, np.ndarray]]:
    from vexel.packs.sem.benchmark import _items

    got = [(n, i, t) for n, i, t in _items(src, None, False) if len(np.unique(t)) - 1 >= min_objects]
    if limit and len(got) > limit:
        got = [got[k] for k in sorted(np.random.default_rng(seed).permutation(len(got))[:limit])]
    return got


def within(a: argparse.Namespace) -> None:
    from vexel.core.instances import evaluate
    from vexel.packs.sem.consensus import choose
    from vexel.packs.sem.objects import particles
    from vexel.runtime import prompt
    from vexel.runtime.model_store import models_dir
    from vexel.train import gate

    sam = prompt.load() if {"sam", "samfix"} & set(a.labels) else None
    rows = json.loads(a.out.read_text()) if a.out.exists() else []
    done = {r["name"] for r in rows}
    bases = {b: model_fn(models_dir() / b.replace("@", "/")) for b in a.base if b != SCRATCH}
    i_shard, n_shard = (int(v) for v in a.shard.split("/"))
    for name, img, truth in items(a.source, a.limit, 12)[i_shard::n_shard]:
        if name in done:
            continue
        w = img.shape[1]
        cut = int(0.45 * w)
        boxes = regions(truth, cut)
        test = relabel(truth[:, cut:])
        if len(boxes) < 3 or test.max() < 5:
            continue
        t0 = time.monotonic()

        def score(lab: np.ndarray) -> dict:
            return keep(evaluate(relabel(lab[:, cut:]), test))

        min_d = max(4.0, 0.35 * median_diameter(truth))
        row: dict = {"name": name, "objects_test": int(test.max()), "diameter": round(median_diameter(truth), 1)}
        cl = {f: particles(img, feature=f, min_diameter=min_d)["labels"] for f in ("bright", "dark")}
        feat = max(cl, key=lambda f: score(cl[f])["f1"])  # generous: the better polarity by the truth
        row["classical"] = score(cl[feat])
        ranked = choose(img, model=next(iter(bases), None))
        row["window"] = score(ranked[0].labels) if ranked and ranked[0].labels is not None else {"f1": 0.0}
        row["window_method"] = ranked[0].label if ranked else None
        found = {b: f(img) for b, f in bases.items()}
        row["base"] = {b: score(lab) for b, lab in found.items()}
        hb = sorted(boxes, key=lambda b: len(np.unique(truth[b[1] : b[3], b[0] : b[2]])))[1]  # the middle one is held back
        row["trained"], row["gate"] = {}, {}
        for src in a.labels:
            labs = {b: (sam_labels(sam, img, truth, b, src == "samfix") if src != "human" else truth[b[1] : b[3], b[0] : b[2]]) for b in boxes}
            if src != "human":
                row[f"{src}_quality"] = keep(evaluate(relabel(np.hstack([labs[b] + (labs[b] > 0) * 10000 * i for i, b in enumerate(boxes)])),
                                                   relabel(np.hstack([truth[b[1] : b[3], b[0] : b[2]] for b in boxes]))))  # fmt: skip
            row["objects_trained"] = sum(len(np.unique(labs[b])) - 1 for b in boxes if b != hb)
            for base, norm in [(b, n) for b in a.base for n in a.norm]:
                key = f"{src}|{base}|{norm}"
                with tempfile.TemporaryDirectory() as d:
                    t1 = time.monotonic()
                    try:
                        f = train([roi(i, as_net(img, norm), labs[b], b) for i, b in enumerate(boxes) if b != hb], base, Path(d), norm=norm)
                    except ValueError as e:
                        row["trained"][key] = {"error": str(e)}
                        continue
                    new = f(img)
                    if a.blend and base != SCRATCH:
                        row["trained"][f"{src}+blend|{base}|{norm}"] = score(blended(base, Path(d), a.blend)(img)) | {"seconds": 0.0}
                row["trained"][key] = score(new) | {"seconds": round(time.monotonic() - t1, 1)}
                x0, y0, x1, y1 = hb
                ht = relabel(labs[hb])  # the person's outlines are the gate's truth
                got = {"model": new, "classical": cl[feat]} | ({"current": found[base]} if base in found else {})
                sc = {k: evaluate(relabel(v[y0:y1, x0:x1]), ht, detail=True) for k, v in got.items()}
                tiles = {k: gate.tile_counts(v, ht.shape) for k, v in sc.items()}
                g = gate.decide(sc, tiles, gate.n_tiles(ht.shape))
                row["gate"][key] = {"enabled": g["enabled"], "verdict": g["verdict"], "objects": g["objects"]}
        rows.append(row)
        a.out.write_text(json.dumps(rows, indent=1))
        tr = " ".join(f"{k[-22:]} {v.get('f1', -1):.2f}" for k, v in row["trained"].items())
        print(f"{name}: classical {row['classical']['f1']:.2f} window {row['window']['f1']:.2f} base "
              + " ".join(f"{v['f1']:.2f}" for v in row["base"].values()) + f" -> {tr} ({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
    report_within(rows)


def boot(d: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report_within(rows: list[dict]) -> None:
    def col(f) -> np.ndarray:
        return np.array([f(r) for r in rows], float)

    if not rows:
        return
    print(f"\n{len(rows)} images")
    print(f"classical (better polarity by truth): F1 {col(lambda r: r['classical']['f1']).mean():.3f}; window's choice {col(lambda r: r['window']['f1']).mean():.3f}")
    for b in rows[0]["base"]:
        print(f"{b}: F1 {col(lambda r: r['base'][b]['f1']).mean():.3f}")
    for k in rows[0]["trained"]:
        base = k.split("|")[1]
        ok = [r for r in rows if "f1" in r["trained"].get(k, {})]
        new = np.array([r["trained"][k]["f1"] for r in ok])
        line = f"{k}: F1 {new.mean():.3f}, IoU {np.mean([r['trained'][k]['mean_iou'] for r in ok]):.3f}, {np.median([r['trained'][k]['seconds'] for r in ok]):.0f} s"
        for what, old in [("base", np.array([r["base"][base]["f1"] for r in ok]) if base in ok[0]["base"] else None), ("window", np.array([r["window"]["f1"] for r in ok]))]:
            if old is not None:
                d = new - old
                lo, hi = boot(d)
                line += f"; vs {what} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], better {np.mean(d > 0.02):.0%}, worse {np.mean(d < -0.02):.0%}"
        on = [r for r in ok if r["gate"].get(k, {}).get("enabled")]
        bad = sum(r["trained"][k]["f1"] < max(r["classical"]["f1"], r["base"].get(base, {"f1": 0})["f1"]) - 0.02 for r in on)
        print(line + f"; gate lets in {len(on)}/{len(ok)}, of them worse on the rest {bad}")


def cross(a: argparse.Namespace) -> None:
    from vexel.core.instances import evaluate
    from vexel.runtime import prompt
    from vexel.runtime.model_store import models_dir

    sam = prompt.load() if "sam" in a.labels else None
    pool, test = items(a.source, 0, 12), items(a.test, a.limit, 1)
    out: list[dict] = json.loads(a.out.read_text()) if a.out.exists() else []
    done = {(r["base"], r["labels"], r["n"], r["seed"]) for r in out}

    def run(f, **tag) -> None:
        s = [keep(evaluate(relabel(f(img)), relabel(t))) for _n, img, t in test]
        out.append(tag | {k: round(float(np.mean([x[k] for x in s])), 4) for k in ("f1", "precision", "recall", "mean_iou", "diameter_error")} | {"per_image": [x["f1"] for x in s]})
        a.out.write_text(json.dumps(out, indent=1))
        print({k: v for k, v in out[-1].items() if k != "per_image"}, flush=True)

    for base in a.base:
        if base != SCRATCH and (base, "none", 0, 0) not in done:
            run(model_fn(models_dir() / base.replace("@", "/")), base=base, labels="none", n=0, seed=0)
        for src in a.labels:
            for n in a.n:
                for seed in range(a.seeds):
                    if (base, src, n, seed) in done:
                        continue
                    pick = np.random.default_rng(100 + seed).permutation(len(pool))[:n]
                    rois = []
                    for j in pick:
                        _nm, img, t = pool[int(j)]
                        for i, b in enumerate(regions(t, img.shape[1])):
                            rois.append(roi(len(rois) + i, as_net(img, a.norm[0]), sam_labels(sam, img, t, b) if src == "sam" else t[b[1] : b[3], b[0] : b[2]], b))
                    with tempfile.TemporaryDirectory() as d:
                        t1 = time.monotonic()
                        f = train(rois, base, Path(d), seed=seed, norm=a.norm[0])
                        run(f, base=base, labels=src, n=n, seed=seed, regions=len(rois), seconds=round(time.monotonic() - t1, 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["within", "cross", "report"])
    ap.add_argument("source")
    ap.add_argument("--test")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--base", action="append", default=[])
    ap.add_argument("--labels", action="append", choices=["human", "sam", "samfix"], default=[])
    ap.add_argument("--n", action="append", type=int, default=[])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--norm", action="append", choices=["region", "image"], default=[])
    ap.add_argument("--blend", type=float, default=0.0)
    ap.add_argument("--shard", default="0/1", help="within: this part of the images (run the parts side by side)")
    a = ap.parse_args()
    if a.mode == "report":  # several shards: r0.json,r1.json
        report_within([r for f in a.source.split(",") if Path(f).exists() for r in json.loads(Path(f).read_text())])
        return 0
    a.norm = a.norm or ["region"]
    a.labels = a.labels or ["human"]
    (within if a.mode == "within" else cross)(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
