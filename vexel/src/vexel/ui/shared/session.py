"""Binding a window's attribute names to its session object (docs/review_modularity.md, M3).

A window's parts (mixins) used to share state as loose window attributes. Each module now keeps
that state in one plain object (``FluoSession``, ``SemSession``); ``bind_session`` turns the old
attribute names into properties that read and write it, so the parts move over one at a time."""

from __future__ import annotations

from typing import Callable


def bind_session(fields: dict[str, str], attr: str = "session") -> Callable[[type], type]:
    """Class decorator: each window name in ``fields`` reads and writes ``self.<attr>.<field>``."""

    def deco(cls: type) -> type:
        for name, fld in fields.items():
            setattr(cls, name, property(lambda self, f=fld: getattr(getattr(self, attr), f),
                                        lambda self, v, f=fld: setattr(getattr(self, attr), f, v)))  # fmt: skip
        return cls

    return deco


__all__ = ["bind_session"]
