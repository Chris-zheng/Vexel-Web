"""The standard models: which model every person starts from, and what may never change it.

Each kind of object has one standard model, named here by its reference and the SHA-256 of its
weights. A model somebody trains is their own: it is saved under a ``user-…`` id
(``user_model_id``), is offered in the lists next to the standard one, and is used without being
asked for only after a person said so (设为我的模型 / 保存为我的模型; 恢复标准模型 undoes it).
Nothing installs over, replaces or removes a standard model (``guard``), and no default is ever
picked by which model happens to be the newest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Standard:
    head: str  # "particles", "droplets"
    ref: str
    sha256: str  # of model.onnx


STANDARD: tuple[Standard, ...] = (
    Standard("particles", "vexel-sem-particles@sem-particles-se-1", "9832254193026466e1528d99f5bad77b18a5d0adf1e104f02dc666a204530e44"),
    Standard("droplets", "vexel-droplet-cells@droplet-cells-local-3", "06b17589faa88fdbe30d0ac4310883b4445367406025f5bda4a8d279fa1a48f1"),
)

USER = "user-"
_TRAINED_HERE = re.compile(r"-ui-\d{8}-\d{6}$")  # versions the windows gave before 0.8.0b8, under the shipped id


class ProtectedModel(ValueError):
    """Somebody tried to overwrite or remove a standard model (the message is shown to them)."""


def standard(ref: str | None) -> Standard | None:
    return next((s for s in STANDARD if s.ref == ref), None)


def is_standard(ref: str | None) -> bool:
    return standard(ref) is not None


def user_model_id(model_id: str) -> str:
    """The id a model trained from ``model_id`` is saved under: never a shipped one."""
    return model_id if model_id.startswith(USER) else (USER + model_id.removeprefix("vexel-"))[:64]


def is_user_model(ref: str) -> bool:
    """Trained by a person here (or on another computer with these windows), not shipped."""
    mid, _, version = ref.partition("@")
    return mid.startswith(USER) or bool(_TRAINED_HERE.search(version))


def default_model(head: str) -> str | None:
    """The standard model for ``head`` when it is installed, else None (the classical method)."""
    from vexel.runtime.model_store import supported, with_head

    if supported() is not None:
        return None
    here = {c.ref: c.sha256 for c in with_head(head)}
    return next((s.ref for s in STANDARD if s.head == head and here.get(s.ref) == s.sha256), None)


def guard(ref: str, sha256: str | None = None) -> None:
    """Raise ``ProtectedModel`` when ``ref`` is a standard model, unless ``sha256`` is its own
    weights (installing the same model again changes nothing)."""
    s = standard(ref)
    if s is not None and sha256 != s.sha256:
        raise ProtectedModel(f"{ref} 是标准模型，不能覆盖或删除；自己训练的模型会另存")


__all__ = ["STANDARD", "ProtectedModel", "Standard", "default_model", "guard", "is_standard", "is_user_model", "standard", "user_model_id"]
