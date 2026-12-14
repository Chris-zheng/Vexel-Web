"""Reading multichannel fluorescence images.

TIFF, OME-TIFF and ImageJ TIFF go through Vexel's own reader (``vexel.readers``); PNG and JPEG
through the image reader. Zeiss CZI, Nikon ND2 and Leica LIF need the ``bioio`` readers
(``bioio``, ``bioio-czi``, ``bioio-nd2``, ``bioio-lif``); without them reading says how to
install them.

Every image becomes a :class:`FluoImage`: channels as float32 ``(C, Y, X)`` in the camera's
own units (not rescaled, so intensities stay comparable between images), the channel names
and a display colour per channel, the pixel size and the level at which the camera saturates.
A z-stack is projected to 2D (maximum by default); a time series uses its first time point.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

BIOIO_SUFFIXES = {".czi", ".nd2", ".lif"}
SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"} | BIOIO_SUFFIXES

# display colours (hex) by dye name; checked in order, first match wins
_DYE_COLOURS: tuple[tuple[str, str], ...] = (
    (r"dapi|hoechst|draq5?\b|nuc(lear)?\s*blue|405|bfp", "#3b82f6"),
    (r"gfp|fitc|alexa\s*-?\s*488|af488|488|cy2|egfp|venus|yfp|calcein", "#22c55e"),
    (r"cy5|alexa\s*-?\s*6[45]\d|af647|647|640|far.?red|apc", "#d946ef"),
    (r"cy3|tritc|alexa\s*-?\s*5[4-9]\d|af5\d\d|5[4-9]\d|mcherry|rfp|tdtomato|texas|pe\b|mkate", "#ef4444"),
    (r"cy7|7\d\d|ir\b", "#a855f7"),
    (r"bf|bright|dic|phase|trans", "#e5e7eb"),
)
_PALETTE = ("#3b82f6", "#22c55e", "#ef4444", "#d946ef", "#f59e0b", "#06b6d4", "#e5e7eb")


@dataclass
class FluoImage:
    channels: np.ndarray  # (C, Y, X) float32, camera units
    names: list[str]
    colours: list[str]  # "#rrggbb" per channel
    pixel_size: float | None = None  # micrometres per pixel, None when unknown
    saturation: float | None = None  # the value at which the camera saturates (None: floating point data)
    source: str = ""
    z_planes: int = 1  # planes projected into this image (1: a 2D image)
    projection: str = ""  # "max", "mean" or "" when 2D
    emission: list[float | None] = field(default_factory=list)  # emission wavelengths in nm, when known
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_channels(self) -> int:
        return int(self.channels.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.channels.shape[1]), int(self.channels.shape[2])

    def channel(self, key: int | str) -> np.ndarray:
        return self.channels[self.index(key)]

    def index(self, key: int | str) -> int:
        """A channel by position or (case-insensitive) name."""
        if isinstance(key, (int, np.integer)):
            if not -self.n_channels <= int(key) < self.n_channels:
                raise IndexError(f"channel {key} of {self.n_channels}")
            return int(key) % self.n_channels
        k = str(key).strip().lower()
        if k.lstrip("-").isdigit():
            return self.index(int(k))
        for i, n in enumerate(self.names):
            if n.lower() == k:
                return i
        raise KeyError(f"no channel {key!r}; channels: {', '.join(self.names)}")

    def with_channels(self, channels: np.ndarray, **changes: Any) -> FluoImage:
        from dataclasses import replace

        return replace(self, channels=np.asarray(channels, np.float32), **changes)


def colour_for(name: str, emission: float | None = None, index: int = 0) -> str:
    """A display colour for a channel: by dye name, else by emission wavelength, else by order."""
    n = name.lower()
    for pattern, colour in _DYE_COLOURS:
        if re.search(pattern, n):
            return colour
    if emission:
        for upper, colour in ((480, "#3b82f6"), (560, "#22c55e"), (630, "#ef4444"), (720, "#d946ef")):
            if emission < upper:
                return colour
        return "#a855f7"
    return _PALETTE[index % len(_PALETTE)]


def assign_colours(names: list[str], emission: list[float | None] | None = None) -> list[str]:
    """One distinct colour per channel: channels whose dye or wavelength is recognised get its
    colour first (the first of two with the same colour keeps it), the rest take unused
    palette colours in order."""
    emission = list(emission or []) + [None] * len(names)
    out: list[str | None] = [None] * len(names)
    used: set[str] = set()
    for i, n in enumerate(names):
        known = colour_for(n, emission[i], -1) if (any(re.search(p, n.lower()) for p, _ in _DYE_COLOURS) or emission[i]) else None
        if known and known not in used:
            out[i] = known
            used.add(known)
    for i in range(len(names)):
        if out[i] is None:
            out[i] = next((p for p in _PALETTE if p not in used), _PALETTE[i % len(_PALETTE)])
            used.add(out[i])  # type: ignore[arg-type]
    return [str(c) for c in out]


def saturation_level(dtype: np.dtype, maximum: float) -> float | None:
    """The camera's saturation value: integer images saturate at 2^bits - 1 for the smallest common
    bit depth (8, 10, 12, 14, 16) that holds the largest value; floating point data has none."""
    if not np.issubdtype(dtype, np.integer):
        return None
    for bits in (8, 10, 12, 14, 16, 32):
        level = float(2**bits - 1)
        if maximum <= level and level <= float(np.iinfo(dtype).max):
            return level
    return float(np.iinfo(dtype).max)


def _ome_emission(path: Path) -> list[float | None]:
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            xml = tf.ome_metadata if tf.is_ome else None
    except Exception:  # noqa: BLE001
        return []
    if not xml:
        return []
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    out: list[float | None] = []
    for el in root.iter():
        if el.tag.endswith("}Channel") or el.tag == "Channel":
            v = el.attrib.get("EmissionWavelength")
            try:
                out.append(float(v) if v else None)
            except ValueError:
                out.append(None)
    return out


def _project(czyx: np.ndarray, how: str) -> tuple[np.ndarray, int]:
    z = czyx.shape[1]
    if z == 1:
        return czyx[:, 0], 1
    if how == "mean":
        return czyx.mean(axis=1), z
    if how == "max":
        return czyx.max(axis=1), z
    if how.isdigit():
        return czyx[:, min(int(how), z - 1)], 1
    raise ValueError(f"projection must be 'max', 'mean' or a plane number, not {how!r}")


def _read_bioio(path: Path, projection: str) -> FluoImage:
    try:
        from bioio import BioImage  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            f"{path.suffix} files need the bioio readers (bioio, bioio-czi, bioio-nd2, bioio-lif). Installed as a tool, add "
            "them with: uv tool install --force <the Vexel wheel> --with bioio --with bioio-czi --with bioio-nd2 --with bioio-lif; "
            "from a checkout: uv pip install bioio bioio-czi bioio-nd2 bioio-lif. "
            "Or save the image as OME-TIFF in the microscope software."
        ) from e
    img = BioImage(path)
    data = np.asarray(img.get_image_data("CZYX", T=0))
    names = [str(n) for n in (img.channel_names or [])]
    px = img.physical_pixel_sizes
    pixel = float(px.X) if px is not None and px.X else None
    return _finish(data, names, pixel, str(path), projection, [], {"reader": "bioio"})


def _finish(czyx: np.ndarray, names: list[str], pixel: float | None, source: str, projection: str,
            emission: list[float | None], meta: dict[str, Any]) -> FluoImage:  # fmt: skip
    dtype = czyx.dtype
    flat, z = _project(np.asarray(czyx), projection)
    chans = np.ascontiguousarray(flat, dtype=np.float32)
    c = chans.shape[0]
    names = [n for n in names][:c]
    names += [f"C{i + 1}" for i in range(len(names), c)]
    if len(set(names)) != len(names):  # duplicate names: make them unique
        names = [f"{n} ({i + 1})" if names.count(n) > 1 else n for i, n in enumerate(names)]
    emission = (list(emission) + [None] * c)[:c]
    colours = assign_colours(names, emission)
    sat = saturation_level(dtype, float(chans.max()) if chans.size else 0.0)
    return FluoImage(channels=chans, names=names, colours=colours, pixel_size=pixel, saturation=sat, source=source,
                     z_planes=z, projection=projection if z > 1 else "", emission=emission, meta=meta)  # fmt: skip


def from_array(data: np.ndarray, names: list[str] | None = None, *, pixel_size: float | None = None,
               axes: str | None = None, projection: str = "max") -> FluoImage:  # fmt: skip
    """A FluoImage from an array: ``(C, Y, X)``, ``(Y, X)`` or ``(Y, X, C)`` (RGB-like, C <= 4),
    or any axes given as e.g. ``"CZYX"``."""
    a = np.asarray(data)
    if axes:
        axes = axes.upper()
        if sorted(axes) != sorted(set(axes)) or not set(axes) <= set("TCZYX") or "Y" not in axes or "X" not in axes:
            raise ValueError(f"axes {axes!r} must be letters of TCZYX including Y and X")
        if "T" in axes:
            a = np.take(a, 0, axis=axes.index("T"))
            axes = axes.replace("T", "")
        for ax in "CZ":
            if ax not in axes:
                a = a[np.newaxis]
                axes = ax + axes
        a = np.transpose(a, [axes.index(ax) for ax in "CZYX"])
    elif a.ndim == 2:
        a = a[np.newaxis, np.newaxis]
    elif a.ndim == 3 and a.shape[-1] <= 4 and a.shape[0] > 4:
        a = np.moveaxis(a, -1, 0)[:, np.newaxis]
    elif a.ndim == 3:
        a = a[:, np.newaxis]
    else:
        raise ValueError(f"cannot tell the axes of an array of shape {a.shape}; pass axes=")
    return _finish(a, list(names or []), pixel_size, "", projection, [], {})


def read(path: str | Path, *, projection: str = "max", pixel_size: float | None = None) -> FluoImage:
    """Read a fluorescence image (see the module docstring). ``pixel_size`` in micrometres
    overrides the file's calibration."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in BIOIO_SUFFIXES:
        img = _read_bioio(path, projection)
    else:
        from vexel.readers import open_volume

        vol = open_volume(path)
        data = np.asarray(vol.data)  # TCZYX
        if data.shape[0] > 1:
            data = data[:1]
        czyx = data[0]
        unit = (vol.space_unit or "px").lower()
        pixel = vol.spacing.get("x")
        to_um = {"um": 1.0, "µm": 1.0, "micron": 1.0, "nm": 1e-3, "mm": 1e3}.get(unit)
        pixel = float(pixel) * to_um if pixel and to_um else None
        names = list(vol.channel_names or [])
        if not names and czyx.shape[0] == 3 and suffix in {".png", ".jpg", ".jpeg", ".bmp"}:
            names = ["Red", "Green", "Blue"]
        img = _finish(czyx, names, pixel, str(path), projection, _ome_emission(path) if suffix in {".tif", ".tiff"} else [],
                      {"reader": vol.metadata.get("reader", ""), "axes": vol.metadata.get("tiff_axes", "")})  # fmt: skip
        if img.n_channels == 3 and names == ["Red", "Green", "Blue"]:
            img.colours = ["#ef4444", "#22c55e", "#3b82f6"]
    if pixel_size is not None:
        if pixel_size <= 0:
            raise ValueError("pixel size must be positive")
        img.pixel_size = float(pixel_size)
    return img


def write_ome_tiff(path: str | Path, img: FluoImage) -> Path:
    """Save channels as an OME-TIFF with names and pixel size (float32)."""
    import tifffile

    path = Path(path)
    meta: dict[str, Any] = {"axes": "CYX", "Channel": {"Name": list(img.names)}}
    if img.pixel_size:
        meta.update(PhysicalSizeX=img.pixel_size, PhysicalSizeY=img.pixel_size, PhysicalSizeXUnit="µm", PhysicalSizeYUnit="µm")
    tifffile.imwrite(path, img.channels.astype(np.float32), ome=True, metadata=meta)
    return path


__all__ = ["BIOIO_SUFFIXES", "SUFFIXES", "FluoImage", "assign_colours", "colour_for", "from_array", "read", "saturation_level", "write_ome_tiff"]
