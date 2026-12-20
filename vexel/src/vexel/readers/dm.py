"""Pure-Python Gatan DigitalMicrograph (.dm3 / .dm4) TEM/STEM reader (M1.2).

Parses the binary DM3 (version 3, 32-bit sizes) and DM4 (version 4, 64-bit sizes) tag tree
without external dependencies, extracting the primary 2D/3D image payload and physical
calibration (``ImageList.ImageData.Calibrations.Dimension.{0,1}.Scale`` & ``Units``).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np

from vexel.core.volume import SpatialVolume
from vexel.readers.base import Reader, normalize_unit, register_reader

# DM tag data type codes -> (struct format char, numpy dtype)
_SCALAR_TYPES: dict[int, tuple[str, np.dtype]] = {
    2: ("h", np.dtype("int16")),
    3: ("i", np.dtype("int32")),
    4: ("H", np.dtype("uint16")),
    5: ("I", np.dtype("uint32")),
    6: ("f", np.dtype("float32")),
    7: ("d", np.dtype("float64")),
    8: ("?", np.dtype("bool")),
    9: ("b", np.dtype("int8")),
    10: ("B", np.dtype("uint8")),
    11: ("q", np.dtype("int64")),
    12: ("Q", np.dtype("uint64")),
}

# DM ImageData.DataType -> numpy dtype
_IMAGE_DTYPES: dict[int, np.dtype] = {
    1: np.dtype("int16"),
    2: np.dtype("float32"),
    6: np.dtype("uint8"),
    7: np.dtype("int32"),
    9: np.dtype("int8"),
    10: np.dtype("uint16"),
    11: np.dtype("uint32"),
    12: np.dtype("float64"),
}


class _DmParser:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0
        if len(buf) < 16:
            raise ValueError("file too small to be a DM3/DM4 image")
        self.version = struct.unpack_from(">I", buf, 0)[0]
        if self.version == 3:
            self.pos = 4
            self.root_len = struct.unpack_from(">I", buf, self.pos)[0]
            self.pos += 4
        elif self.version == 4:
            self.pos = 4
            self.root_len = struct.unpack_from(">Q", buf, self.pos)[0]
            self.pos += 8
        else:
            raise ValueError(f"unsupported Gatan DM version {self.version} (expected 3 or 4)")
        byte_order = struct.unpack_from(">I", buf, self.pos)[0]
        self.pos += 4
        self.endian = "<" if byte_order == 1 else ">"

    def _u_size(self) -> int:
        if self.version == 4:
            v = struct.unpack_from(">Q", self.buf, self.pos)[0]
            self.pos += 8
            return int(v)
        v = struct.unpack_from(">I", self.buf, self.pos)[0]
        self.pos += 4
        return int(v)

    def read_tag_group(self) -> dict[str, Any]:
        _sorted = self.buf[self.pos]
        _open = self.buf[self.pos + 1]
        self.pos += 2
        n_tags = self._u_size()
        out: dict[str, Any] = {}
        anon = 0
        for _ in range(n_tags):
            if self.pos >= len(self.buf):
                break
            kind = self.buf[self.pos]
            self.pos += 1
            name_len = struct.unpack_from(">H", self.buf, self.pos)[0]
            self.pos += 2
            name = self.buf[self.pos : self.pos + name_len].decode("latin1", errors="replace")
            self.pos += name_len
            if not name:
                name = str(anon)
                anon += 1
            if self.version == 4:
                _total_bytes = self._u_size()
            if kind == 20:  # TagGroup
                out[name] = self.read_tag_group()
            elif kind == 21:  # TagEntry
                out[name] = self._read_tag_entry()
            else:
                raise ValueError(f"unexpected DM tag marker {kind} at offset {self.pos}")
        return out

    def _read_tag_entry(self) -> Any:
        marker = self.buf[self.pos : self.pos + 4]
        if marker != b"%%%%":
            raise ValueError(f"missing DM tag marker '%%%%' at offset {self.pos}")
        self.pos += 4
        n_info = self._u_size()
        info = [self._u_size() for _ in range(n_info)]
        return self._read_encoded(info, 0)[0]

    def _read_encoded(self, info: list[int], idx: int) -> tuple[Any, int]:
        code = info[idx]
        if code in _SCALAR_TYPES:
            fmt, _dt = _SCALAR_TYPES[code]
            val = struct.unpack_from(self.endian + fmt, self.buf, self.pos)[0]
            self.pos += struct.calcsize(fmt)
            return val, idx + 1
        if code == 18:  # string
            length = info[idx + 1]
            raw = self.buf[self.pos : self.pos + length]
            self.pos += length
            return raw.decode("utf-16-le", errors="replace") if length % 2 == 0 and b"\x00" in raw else raw.decode("latin1", errors="replace"), idx + 2
        if code == 15:  # struct
            n_fields = info[idx + 2]
            cur = idx + 3
            vals = []
            for _ in range(n_fields):
                cur += 1  # field name length (always 0 in DM)
                v, cur = self._read_encoded(info, cur)
                vals.append(v)
            return tuple(vals), cur
        if code == 20:  # array
            elem_code = info[idx + 1]
            if elem_code in _SCALAR_TYPES:
                count = info[idx + 2]
                fmt, dt = _SCALAR_TYPES[elem_code]
                nbytes = count * dt.itemsize
                arr = np.frombuffer(self.buf, dtype=dt.newbyteorder(self.endian), count=count, offset=self.pos).copy()
                self.pos += nbytes
                return arr, idx + 3
            if elem_code == 15:  # array of structs
                n_fields = info[idx + 3]
                count = info[idx + 4 + 2 * n_fields]
                out = []
                for _ in range(count):
                    v, _ = self._read_encoded(info, idx + 1)
                    out.append(v)
                return out, idx + 5 + 2 * n_fields
            raise ValueError(f"unsupported DM array element type {elem_code}")
        raise ValueError(f"unsupported DM encoded type {code}")


def _decode_dm_string(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, np.ndarray) and val.dtype in (np.uint16, np.int16):
        return "".join(chr(int(c)) for c in val if int(c) > 0)
    return str(val or "")


def read_dm(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode a Gatan DM3 or DM4 file into ``(array, metadata)``."""
    raw = Path(path).read_bytes()
    parser = _DmParser(raw)
    root = parser.read_tag_group()
    img_list = root.get("ImageList")
    if not isinstance(img_list, dict):
        raise ValueError(f"{path}: DM file has no ImageList")

    # Pick the largest non-thumbnail image entry
    best_data: np.ndarray | None = None
    best_entry: dict[str, Any] = {}
    for entry in img_list.values():
        if not isinstance(entry, dict):
            continue
        imd = entry.get("ImageData")
        if not isinstance(imd, dict) or "Data" not in imd or "Dimensions" not in imd:
            continue
        dims_group = imd["Dimensions"]
        dims = [int(dims_group[k]) for k in sorted(dims_group.keys(), key=lambda x: int(x) if x.isdigit() else 999)]
        if len(dims) < 2 or min(dims[:2]) <= 0:
            continue
        payload = imd["Data"]
        if not isinstance(payload, np.ndarray):
            continue
        dt_code = int(imd.get("DataType", 0))
        if dt_code in _IMAGE_DTYPES and payload.dtype != _IMAGE_DTYPES[dt_code]:
            target_dt = _IMAGE_DTYPES[dt_code].newbyteorder(parser.endian)
            if payload.nbytes == int(np.prod(dims)) * target_dt.itemsize:
                payload = payload.view(target_dt)
        shape = tuple(reversed(dims))  # DM stores (X, Y[, Z]) -> numpy (Z?, Y, X)
        if payload.size != int(np.prod(shape)):
            continue
        arr = payload.reshape(shape)
        if best_data is None or arr.size > best_data.size:
            best_data = arr
            best_entry = imd

    if best_data is None:
        raise ValueError(f"{path}: could not locate an image array in DM file")

    meta: dict[str, Any] = {"dm_version": parser.version}
    cal = best_entry.get("Calibrations", {})
    dim_cal = cal.get("Dimension", {}) if isinstance(cal, dict) else {}
    if isinstance(dim_cal, dict):
        d0 = dim_cal.get("0", {})
        d1 = dim_cal.get("1", {})
        if isinstance(d0, dict) and d0.get("Scale"):
            meta["pixel_size_x"] = float(d0["Scale"])
            meta["unit_x"] = normalize_unit(_decode_dm_string(d0.get("Units", "")))
        if isinstance(d1, dict) and d1.get("Scale"):
            meta["pixel_size_y"] = float(d1["Scale"])
    return best_data, meta


class DmReader(Reader):
    name = "gatan_dm"

    def can_read(self, path: Path) -> bool:
        return path.is_file() and path.suffix.lower() in {".dm3", ".dm4"}

    def open(self, path: Path) -> SpatialVolume:
        arr, meta = read_dm(path)
        axes = "ZYX" if arr.ndim == 3 else "YX"
        spacing: dict[str, float] = {}
        if meta.get("pixel_size_x"):
            spacing["x"] = float(meta["pixel_size_x"])
            spacing["y"] = float(meta.get("pixel_size_y") or meta["pixel_size_x"])
        return SpatialVolume.from_array(
            da.from_array(arr, chunks=arr.shape),
            axes,
            spacing=spacing,
            space_unit=meta.get("unit_x") or "px",
            source=str(path),
            metadata={"reader": self.name, **meta},
        )


register_reader(DmReader())
