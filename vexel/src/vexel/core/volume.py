"""SpatialVolume: a lazy N-D array with fixed TCZYX axis semantics and physical spacing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import dask.array as da
import numpy as np

AXES = "TCZYX"


@dataclass
class SpatialVolume:
    """Lazy 5-D array in ``TCZYX`` order.

    ``spacing`` maps the axes ``t``, ``z``, ``y``, ``x`` to a physical step. When the
    pixel size is unknown the spatial spacing is 1.0 with ``space_unit == "px"``; when
    the frame interval is unknown ``spacing["t"]`` is 1.0 with ``time_unit == "frame"``.
    No resampling is ever done here: anisotropy is passed to operators through spacing.
    """

    data: da.Array
    spacing: dict[str, float] = field(default_factory=dict)
    space_unit: str = "px"
    time_unit: str = "frame"
    channel_names: list[str] | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _explicit_axes: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)
    _closers: list[Any] = field(default_factory=list, repr=False, compare=False)  # what close() releases
    _fast_read: Any = field(default=None, repr=False, compare=False)  # a reader's (t, z slice) -> CZYX ndarray

    def read_timepoint(self, t: int = 0, z: slice | None = None) -> np.ndarray:
        """Time point ``t`` as a NumPy ``(C, Z, Y, X)`` array, only the planes ``z`` when given.

        Decoded straight into one array (a reader's own path when it registered one, e.g. TIFF
        pages read by tifffile): about half the peak memory of ``np.asarray(data[t])``, which
        holds every chunk and their concatenation at once, and faster."""
        sl = z if z is not None else slice(None)
        part = self.data[int(t), :, sl]
        if self._fast_read is not None:
            try:
                out = self._fast_read(int(t), sl)
                if tuple(out.shape) == tuple(part.shape):
                    return out
            except Exception:  # noqa: BLE001 - the generic path below reads every layout
                pass
        out = np.empty(part.shape, part.dtype)
        da.store(part, out, lock=False)
        return out

    def close(self) -> None:
        """Release the file the lazy data reads from (a reader registers it); ``data`` must not be
        computed afterwards. Without this the file stays open until garbage collection, which on
        Windows keeps it locked (it cannot be moved, renamed or deleted)."""
        self._fast_read = None
        while self._closers:
            try:
                self._closers.pop()()
            except Exception:  # noqa: BLE001 - closing is best effort
                pass

    def __post_init__(self) -> None:
        if self.data.ndim != 5:
            raise ValueError(f"SpatialVolume needs a 5-D TCZYX array, got {self.data.ndim}-D")
        if not self._explicit_axes:
            self._explicit_axes = frozenset(self.spacing.keys())
        self.spacing = {ax: float(self.spacing.get(ax, 1.0)) for ax in "tzyx"}

    @classmethod
    def from_array(
        cls,
        array: Any,
        axes: str,
        *,
        chunks: Any = None,
        **kwargs: Any,
    ) -> "SpatialVolume":
        """Wrap a numpy/dask/zarr array whose axes are a subset of ``TCZYX`` in any order."""
        axes = axes.upper()
        if len(axes) != array.ndim:
            raise ValueError(f"axes {axes!r} do not match array with {array.ndim} dimensions")
        if len(set(axes)) != len(axes) or not set(axes) <= set(AXES):
            raise ValueError(f"axes must be unique letters from {AXES}, got {axes!r}")
        if isinstance(array, da.Array):
            data = array
        else:
            if chunks is None:
                # One chunk per frame/plane: the natural unit for frame-scope operators.
                chunks = tuple(-1 if ax in "YX" else 1 for ax in axes)
            data = da.from_array(array, chunks=chunks)
        order = [axes.index(ax) for ax in AXES if ax in axes]
        data = data.transpose(order)
        for i, ax in enumerate(AXES):
            if ax not in axes:
                data = da.expand_dims(data, i)
        return cls(data=data, **kwargs)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.data.shape)

    @property
    def sizes(self) -> dict[str, int]:
        return dict(zip(AXES, self.shape))

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    def frames(self, channel: int = 0, z: int | str = 0) -> da.Array:
        """Lazy ``(T, Y, X)`` view of one channel: a single z-plane (int), or ``"max"`` / ``"mean"`` projection across Z."""
        sizes = self.sizes
        if not 0 <= channel < sizes["C"]:
            raise IndexError(f"channel {channel} out of range (volume has {sizes['C']})")
        if isinstance(z, str):
            if z not in ("max", "mean"):
                raise ValueError(f"z projection must be 'max', 'mean', or an integer plane, got {z!r}")
            if sizes["Z"] == 1:
                return self.data[:, channel, 0]
            stack = self.data[:, channel, :]
            return stack.max(axis=1) if z == "max" else stack.astype(np.float32).mean(axis=1)
        if not 0 <= z < sizes["Z"]:
            raise IndexError(f"z {z} out of range (volume has {sizes['Z']})")
        return self.data[:, channel, z]

    def describe(self) -> dict[str, Any]:
        """Metadata only; never touches pixels."""
        return {
            "source": self.source,
            "axes": AXES,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "nbytes": self.nbytes,
            "spacing": dict(self.spacing),
            "space_unit": self.space_unit,
            "time_unit": self.time_unit,
            "channel_names": self.channel_names,
            "metadata": self.metadata,
        }
