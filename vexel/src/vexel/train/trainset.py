"""The organisation's training set on this computer (docs/plan_next_phase.md 2.1b, Q3).

Every usable training region of any image (complete, partial, or a corrected particle measurement)
can be added; a model is then trained on all of them, not only on the image open now. Each region
keeps where it came from: the image (SHA-256 and name), its box, the pixel size, the class names,
which particles a person reviewed (``corrections.Applied.reviewed``), how its labels were made and
the classical method's settings (the baseline a model is compared with).

The test set is split **by image** and fixed: when an image first enters it is put in the training
part or the test part, and it stays there. The first image always trains; from the second on about
one image in four (with at least one complete region) is a test image, until the test part has
``TEST_FULL_OBJECTS`` reviewed particles on ``TEST_FULL_IMAGES`` images. A test image's regions are
never trained on; every model version is scored on the same test images (``test_version`` changes
only when the test images or their labels change). Partial regions and corrected measurements are
never test data.

The set lives under ``~/.vexel/train/trainset/<name>`` (``VEXEL_ORG`` or "default"): one per
organisation. Customer images stay on this computer; they go to a rented GPU only with the
organisation's consent, as before.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "vexel-trainset/1"
TEST_EVERY = 4  # about one image in four (from the second) is a test image
TEST_FULL_OBJECTS = 300  # the test part stops growing at this many reviewed particles ...
TEST_FULL_IMAGES = 3  # ... on at least this many images


def org_name() -> str:
    name = os.environ.get("VEXEL_ORG", "").strip() or "default"
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:64] or "default"


def root(name: str | None = None) -> Path:
    """``VEXEL_TRAINSET`` (a folder holding the sets), else ``~/.vexel/train/trainset``."""
    base = os.environ.get("VEXEL_TRAINSET")
    if base:
        return Path(base) / (name or org_name())
    home = Path(os.environ.get("VEXEL_HOME", Path.home() / ".vexel"))
    return home / "train" / "trainset" / (name or org_name())


@dataclass
class TrainSet:
    path: Path
    task: str = "sem_particles"
    classes: list[str] = field(default_factory=list)  # names of classes 1..
    version: int = 0  # every change
    test_version: int = 0  # changes only when the test images or their labels change
    images: dict[str, dict[str, Any]] = field(default_factory=dict)  # sha256 -> name, split, license, customer, pixel_size, added
    regions: list[dict[str, Any]] = field(default_factory=list)  # key, image, region id, box, complete, objects, reviewed, source, classical, file

    # -- reading and writing ---------------------------------------------------------------

    @classmethod
    def open(cls, name: str | None = None, path: str | Path | None = None) -> TrainSet:
        p = Path(path) if path else root(name)
        try:
            d = json.loads((p / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(p)
        if d.get("format") != FORMAT:
            raise ValueError(f"{p}: not a {FORMAT} training set")
        return cls(p, d.get("task", "sem_particles"), list(d.get("classes", [])), int(d.get("version", 0)), int(d.get("test_version", 0)),
                   dict(d.get("images", {})), list(d.get("regions", [])))  # fmt: skip

    def save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        d = {"format": FORMAT, "task": self.task, "classes": self.classes, "version": self.version, "test_version": self.test_version,
             "images": self.images, "regions": self.regions}  # fmt: skip
        tmp = self.path / "index.json.tmp"
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path / "index.json")

    # -- what is in it -----------------------------------------------------------------------

    def split_of(self, sha: str) -> str:
        return self.images.get(sha, {}).get("split", "train")

    def regions_of(self, split: str | None = None, image: str | None = None) -> list[dict[str, Any]]:
        return [r for r in self.regions if (split is None or self.split_of(r["image"]) == split) and (image is None or r["image"] == image)]

    def test_regions(self) -> list[dict[str, Any]]:
        return [r for r in self.regions_of("test") if r["complete"]]

    def summary(self) -> dict[str, Any]:
        tr_imgs = {r["image"] for r in self.regions_of("train")}
        te = self.test_regions()
        return {"version": self.version, "test_version": self.test_version, "images": len({r["image"] for r in self.regions}),
                "regions": len(self.regions), "train_images": len(tr_imgs), "train_regions": len(self.regions_of("train")),
                "test_images": len({r["image"] for r in te}), "test_regions": len(te), "test_objects": sum(r["reviewed"] for r in te),
                "classes": list(self.classes), "customer": any(i.get("customer") for i in self.images.values())}  # fmt: skip

    def _test_full(self) -> bool:
        te = self.test_regions()
        return len({r["image"] for r in te}) >= TEST_FULL_IMAGES and sum(r["reviewed"] for r in te) >= TEST_FULL_OBJECTS

    # -- adding and removing -----------------------------------------------------------------

    def _class_index(self, names: list[str]) -> np.ndarray:
        """Map from a record's class numbers (0 background, 1..) to this set's, adding new names."""
        lut = [0]
        for n in names:
            if n not in self.classes:
                self.classes.append(n)
            lut.append(self.classes.index(n) + 1)
        return np.asarray(lut, np.int16)

    def add(self, sha: str, name: str, items: list[dict[str, Any]], *, license: str, customer: bool, pixel_size: float | None = None,
            class_names: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
        """Put an image's regions (``annotate.region_items``) in the set, replacing what the set had
        of that image. A new image is given its split here (``TEST_EVERY``); a known one keeps it.
        Returns {"split", "added", "replaced"}."""
        if not items:
            raise ValueError("no usable training regions in this image")
        if not license.strip():
            raise ValueError("license: required")
        new = sha not in self.images
        if new:
            has_complete = any(it["complete"] for it in items)
            before = len({r["image"] for r in self.regions if r["complete"]})
            n_test = len({r["image"] for r in self.test_regions()})
            test = has_complete and before >= 1 and n_test * TEST_EVERY < before + 1 and not self._test_full()
            self.images[sha] = {"name": name, "split": "test" if test else "train", "added": time.strftime("%Y-%m-%d %H:%M")}
        self.images[sha].update(name=name, license=license, customer=bool(customer), pixel_size=pixel_size)
        old = self.regions_of(image=sha)
        for r in old:
            (self.path / r["file"]).unlink(missing_ok=True)
        self.regions = [r for r in self.regions if r["image"] != sha]
        # class numbers follow the names: an image naming one class in a set with several gets that class's number
        lut = self._class_index(list(class_names)) if class_names and (len(class_names) >= 2 or len(self.classes) >= 2) else None
        (self.path / "regions").mkdir(parents=True, exist_ok=True)
        for it in items:
            key = f"{sha[:16]}-A{it['id']}"
            labels = np.asarray(it["labels"], np.int32)
            arrays: dict[str, np.ndarray] = {"image": np.asarray(it["image"], np.float32), "labels": labels,
                                             "reviewed": np.asarray(it["reviewed"], bool)}  # fmt: skip
            if it.get("levels"):
                arrays["levels"] = np.asarray(it["levels"], np.float32)
            cm = it.get("classes")
            if cm is not None:
                cm = np.asarray(cm, np.int16)
                if lut is not None:
                    cm = np.where(cm > 0, lut[np.clip(cm, 0, len(lut) - 1)], cm).astype(np.int16)
                arrays["classes"] = cm
            np.savez_compressed(self.path / "regions" / f"{key}.npz", **arrays)
            rev = it["reviewed"]
            n_rev = sum(1 for j in np.unique(labels[labels > 0]) if j < len(rev) and rev[j])
            self.regions.append({"key": key, "image": sha, "region": it["id"], "box": list(it["box"]), "complete": bool(it["complete"]),
                                 "objects": int(it["objects"]), "reviewed": int(n_rev), "source": it.get("source", ""),
                                 "classical": dict(it.get("classical") or {}), "file": f"regions/{key}.npz",
                                 "added": time.strftime("%Y-%m-%d %H:%M")})  # fmt: skip
        self.version += 1
        if self.split_of(sha) == "test":
            self.test_version += 1
        self.save()
        return {"split": self.split_of(sha), "added": len(items), "replaced": len(old), "new_image": new}

    def remove_image(self, sha_or_name: str) -> int:
        """Take an image's regions out of the set (by SHA-256, its start, or its file name)."""
        hits = [s for s, i in self.images.items() if s == sha_or_name or s.startswith(sha_or_name) or i.get("name") == sha_or_name]
        n = 0
        for sha in hits:
            was_test = self.split_of(sha) == "test"
            for r in self.regions_of(image=sha):
                (self.path / r["file"]).unlink(missing_ok=True)
                n += 1
            self.regions = [r for r in self.regions if r["image"] != sha]
            del self.images[sha]
            self.version += 1
            self.test_version += int(was_test)
        if hits:
            self.save()
        return n

    def clear(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
        self.__init__(self.path)  # type: ignore[misc]

    # -- samples for training and testing ----------------------------------------------------

    def load(self, r: dict[str, Any]) -> dict[str, np.ndarray]:
        with np.load(self.path / r["file"]) as z:
            return {k: z[k] for k in z.files}

    def samples(self, split: str, exclude_image: str | None = None) -> list[Any]:
        """``vexel.train.bundle.Sample`` of the training part (unreviewed particles weighted down,
        ``annotate.weight_map``) or of the test part (complete regions only; unreviewed particles in
        ``Sample.ignore``)."""
        from vexel.core.instances import unreviewed_ids, weight_map
        from vexel.train.bundle import Sample

        rows = self.test_regions() if split == "test" else self.regions_of("train")
        out = []
        for r in rows:
            if exclude_image and r["image"] == exclude_image:
                continue
            a = self.load(r)
            cm = a.get("classes")
            name = self.images.get(r["image"], {}).get("name", r["image"][:12])
            smp = Sample(a["image"], {"particles": a["labels"]}, f"{name} A{r['region']} (trainset v{self.version}; labels: {r['source']})",
                         {"particles": cm} if cm is not None else {})  # fmt: skip
            if split == "test":
                smp.ignore = {"particles": unreviewed_ids(a["labels"], a["reviewed"])}
            else:
                w = weight_map(a["labels"], a["reviewed"])
                if w is not None:
                    smp.weights = {"particles": w}
            smp.pixel_size = self.images.get(r["image"], {}).get("pixel_size")
            smp.classical = dict(r.get("classical") or {})
            smp.group = r["image"]
            if "levels" in a:  # regions added before 0.8.0b8 have none: pooled over the image's regions
                smp.levels = (float(a["levels"][0]), float(a["levels"][1]))
            out.append(smp)
        return out

    def classical(self, test: list[Any]) -> list[np.ndarray]:
        """The classical method's particles on each test sample (its region's own settings)."""
        from vexel import modules

        classical_labels = modules.part(self.task.split("_")[0], "classical_labels")  # task "sem_particles" -> module "sem"
        return [classical_labels(s.image, s.classical) for s in test]

    def stamp(self) -> dict[str, Any]:
        """What a model card records about the data it was trained and tested on."""
        s = self.summary()
        return {"name": self.path.name, "version": self.version, "test_version": self.test_version, "train_regions": s["train_regions"],
                "train_images": s["train_images"], "test_regions": s["test_regions"], "test_images": s["test_images"]}  # fmt: skip


def training_data(ts: TrainSet, sha: str, here_train: list[Any], here_test: list[Any], here_classical: list[Any]) -> tuple[list[Any], list[Any], list[Any], list[str]]:  # fmt: skip
    """(train, test, classical labels of the test, notes) for one training run from the set, with
    the image open now (``sha``) already added. With test images in the set, train on every
    training image whole and test on the fixed test images. Without (the first image or images),
    the image open now is split within itself as before (``here_*``: ``annotate.split_samples``)
    and the other training images train whole."""
    test = ts.samples("test")
    if test:
        notes = [f"trainset v{ts.version}: {len({r['image'] for r in ts.regions_of('train')})} training image(s), "
                 f"fixed test set v{ts.test_version}: {len({r['image'] for r in ts.test_regions()})} image(s)"]  # fmt: skip
        return ts.samples("train"), test, ts.classical(test), notes
    if ts.split_of(sha) == "test":  # cannot happen: a test image needs a training image before it
        here_train = []
    others = ts.samples("train", exclude_image=sha)
    notes = [f"trainset v{ts.version}: no test image yet - held back within this image"]
    return others + list(here_train), list(here_test), list(here_classical), notes


__all__ = ["FORMAT", "TEST_EVERY", "TEST_FULL_IMAGES", "TEST_FULL_OBJECTS", "TrainSet", "org_name", "root", "training_data"]
