"""Reading multichannel fluorescence images.

TIFF, OME-TIFF and ImageJ TIFF go through Vexel's own reader (``vexel.readers``); PNG and JPEG
through the image reader. Zeiss CZI, Nikon ND2 and Leica LIF need the ``bioio`` readers, the
``fluo-formats`` extra (``bioio``, ``bioio-czi``, ``bioio-nd2``, ``bioio-lif``, locked in
``uv.lock``); without them reading says how to install them.

Every image becomes a :class:`FluoImage`: channels as float32 ``(C, Y, X)`` in the camera's
own units (not rescaled, so intensities stay comparable between images), the channel names
and a display colour per channel, the pixel size and the level at which the camera saturates.
A z-stack is projected to 2D for the analysis (maximum by default) and kept as ``stack`` for
viewing (planes, orthogonal views, 3D projections; see ``volume``); a time series uses its first time point.
"""

from __future__ import annotations

import math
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
    (r"bf|bright|dic|phase|trans|\btd\b", "#e5e7eb"),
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
    excitation: list[float | None] = field(default_factory=list)  # excitation (laser) wavelengths in nm, when known
    meta: dict[str, Any] = field(default_factory=dict)
    stack: np.ndarray | None = None  # (C, Z, Y, X) as read, kept for a z-stack (None: 2D, or too big to keep)
    z_step: float | None = None  # micrometres between planes, when known
    n_timepoints: int = 1  # number of T frames in the source file
    timepoint: int = 0  # active 0-based T index
    scenes: list[str] = field(default_factory=list)  # available scenes/FOVs in multi-scene files
    optics: dict[str, Any] = field(default_factory=dict)  # objective and detection from the metadata (see ``read_optics``)

    def planes(self, how: str | int) -> np.ndarray:
        """``(C, Y, X)`` float32 of the stack: "max" or "mean" projection, or one plane (0-based)."""
        if self.stack is None:
            return self.channels
        return np.ascontiguousarray(_project(np.asarray(self.stack), str(how))[0], dtype=np.float32)

    def analysed_as(self, how: str | int) -> FluoImage:
        """The same image with ``channels`` from ``how`` (see ``planes``): what the analysis measures."""
        import dataclasses

        if self.stack is None:
            return self
        return dataclasses.replace(self, channels=self.planes(how), projection=str(how), meta=dict(self.meta))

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


_GENERIC = re.compile(r"^\s*(c|ch|channel)\s*[:_ ]?\s*\d+\s*$", re.I)  # "C1", "Ch 2", "Channel:0"


def wavelength_of(name: str, excitation: float | None = None, emission: float | None = None) -> tuple[float | None, float | None]:
    """(excitation, emission) in nm: from the metadata, else a laser line written in the
    channel's name ("405", "Ex488", "561 nm", "AF647"), taken as the excitation."""
    if excitation is None:
        m = re.search(r"(?<!\d)(3[5-9]\d|[4-7]\d\d)(?!\d)", name)
        excitation = float(m.group(1)) if m else None
    return excitation, emission


def wavelength_text(name: str, excitation: float | None = None, emission: float | None = None) -> str:
    """"激发 488 nm · 发射 520 nm", one of them, or "" (Chinese; the window translates)."""
    ex, em = wavelength_of(name, excitation, emission)
    parts = ([f"激发 {ex:.0f} nm"] if ex else []) + ([f"发射 {em:.0f} nm"] if em else [])
    return " · ".join(parts)


def colour_for(name: str, emission: float | None = None, index: int = 0, excitation: float | None = None) -> str:
    """A display colour for a channel: by dye name, else by emission wavelength, else by the
    excitation (laser) line, else by order. Laser lines follow the usual dyes: 405 blue (DAPI),
    488 green (GFP), 561 red (Cy3, mCherry), 633-647 magenta (Cy5)."""
    n = name.lower()
    for pattern, colour in _DYE_COLOURS:
        if re.search(pattern, n):
            return colour
    if excitation and not emission:
        for upper, colour in ((440, "#3b82f6"), (520, "#22c55e"), (610, "#ef4444"), (700, "#d946ef")):
            if excitation < upper:
                return colour
        return "#a855f7"
    if emission:
        for upper, colour in ((480, "#3b82f6"), (560, "#22c55e"), (630, "#ef4444"), (720, "#d946ef")):
            if emission < upper:
                return colour
        return "#a855f7"
    return _PALETTE[index % len(_PALETTE)]


def assign_colours(names: list[str], emission: list[float | None] | None = None, excitation: list[float | None] | None = None) -> list[str]:
    """One distinct colour per channel: channels whose dye or wavelength is recognised get its
    colour first (the first of two with the same colour keeps it), the rest take unused
    palette colours in order."""
    emission = list(emission or []) + [None] * len(names)
    excitation = list(excitation or []) + [None] * len(names)
    out: list[str | None] = [None] * len(names)
    used: set[str] = set()
    for i, n in enumerate(names):
        known = (colour_for(n, emission[i], -1, excitation[i])
                 if (any(re.search(p, n.lower()) for p, _ in _DYE_COLOURS) or emission[i] or excitation[i]) else None)  # fmt: skip
        if known and known not in used:
            out[i] = known
            used.add(known)
    for i in range(len(names)):
        if out[i] is None:
            out[i] = next((p for p in _PALETTE if p not in used), _PALETTE[i % len(_PALETTE)])
            used.add(out[i])  # type: ignore[arg-type]
    return [str(c) for c in out]


def saturation_level(dtype: np.dtype, maximum: float | None = None, *, significant_bits: int | None = None) -> float | None:
    """The camera's saturation value.

    Priority:
    1. Explicit detector bit depth (``significant_bits`` from OME-XML ``Pixels@SignificantBits``
       or a user override): ``2**bits - 1`` (clamped to the container dtype maximum for integers).
    2. Integer dtype container maximum (``np.iinfo(dtype).max``). We never guess a smaller bit
       depth from the image's brightest pixel, because a dim 16-bit image (e.g. max 250) would be
       misclassified as an 8-bit camera and produce false saturation alarms.
    3. Floating-point images have no intrinsic integer ceiling (returns ``None``).
    """
    is_int = np.issubdtype(dtype, np.integer)
    if significant_bits is not None and int(significant_bits) > 0:
        level = float(2 ** int(significant_bits) - 1)
        if is_int:
            return min(level, float(np.iinfo(dtype).max))
        return level
    if not is_int:
        return None
    return float(np.iinfo(dtype).max)


def bit_depth_unknown(img: "FluoImage") -> bool:
    """True when saturation is judged from the container type alone (a 16- or 32-bit integer
    image whose file does not record the camera's bit depth): a 12- or 14-bit camera saved as
    16 bit then never shows as saturated, so the user should say what the camera is."""
    return img.saturation is not None and img.saturation > 255 and "significant_bits" not in img.meta


def likely_bit_depth(img: "FluoImage") -> int | None:
    """The smallest common camera bit depth (10, 12, 14) that holds the image's brightest value,
    when that is below the container's: only a hint for the user, never applied on its own."""
    if img.saturation is None:
        return None
    top = float(img.stack.max()) if img.stack is not None and img.stack.size else float(img.channels.max()) if img.channels.size else 0.0
    for bits in (10, 12, 14):
        if top <= 2**bits - 1 < img.saturation:
            return bits
    return None


def _ome_emission(path: Path) -> list[float | None]:
    return _ome_wavelengths(path)[1]


def _ome_pixel_meta(path: Path) -> tuple[list[float | None], list[float | None], int | None]:
    """``(excitation, emission, significant_bits)`` from an OME-TIFF's metadata."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            xml = tf.ome_metadata if tf.is_ome else None
    except Exception:  # noqa: BLE001
        return [], [], None
    if not xml:
        return [], [], None
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return [], [], None
    ex: list[float | None] = []
    em: list[float | None] = []
    sig_bits: int | None = None
    for el in root.iter():
        if sig_bits is None and (el.tag.endswith("}Pixels") or el.tag == "Pixels"):
            raw_sb = el.attrib.get("SignificantBits")
            if raw_sb:
                try:
                    val = int(raw_sb)
                    if val > 0:
                        sig_bits = val
                except ValueError:
                    pass
        if el.tag.endswith("}Channel") or el.tag == "Channel":
            for key, out in (("ExcitationWavelength", ex), ("EmissionWavelength", em)):
                v = el.attrib.get(key)
                try:
                    out.append(float(v) if v else None)
                except ValueError:
                    out.append(None)
    return ex, em, sig_bits


_MODALITY = {"widefield": "widefield", "laserscanningconfocalmicroscopy": "confocal", "spinningdiskconfocal": "spinning_disk",
             "slitscanconfocal": "confocal", "multiphotonmicroscopy": "multiphoton", "lightsheet": "lightsheet",
             "singlemoleculeimaging": "widefield", "totalinternalreflection": "widefield", "epifluorescence": "widefield"}


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 and math.isfinite(f) else None


def _enum_text(v: Any) -> str:
    v = getattr(v, "value", v)
    return str(v or "").strip()


def _optics_dict(na: Any, immersion: Any, index: Any, magnification: Any, pinholes: list[Any], modes: list[Any],
                 pinhole_unit: str = "µm") -> dict[str, Any]:  # fmt: skip
    """The optics fields that are known (absent keys: not in the file)."""
    out: dict[str, Any] = {}
    if (v := _num(na)) is not None:
        out["na"] = v
    imm = _enum_text(immersion).lower()
    if imm and imm not in ("other", "unknown"):
        out["immersion"] = imm
    if (v := _num(index)) is not None:
        out["refractive_index"] = v
    if (v := _num(magnification)) is not None:
        out["magnification"] = v
    scale = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3}.get(pinhole_unit.lower().replace("micrometer", "um"), 1.0)
    ph = [(_num(p) or 0.0) * scale or None for p in pinholes]
    if any(ph):
        out["pinhole_um"] = ph
    kinds = [_MODALITY.get(re.sub(r"[^a-z]", "", _enum_text(m).lower()), "") for m in modes]
    if any(kinds):
        out["modality"] = next(k for k in kinds if k)
    return out


def _ome_optics_xml(xml: str) -> dict[str, Any]:
    """NA, immersion, refractive index, magnification, pinhole and modality from OME-XML."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return {}

    def tag(el: ET.Element) -> str:
        return el.tag.rsplit("}", 1)[-1]

    obj: dict[str, str] = {}
    settings: dict[str, str] = {}
    pinholes: list[Any] = []
    modes: list[Any] = []
    unit = "µm"
    for el in root.iter():
        t = tag(el)
        if t == "Objective" and not obj:
            obj = dict(el.attrib)
        elif t == "ObjectiveSettings" and not settings:
            settings = dict(el.attrib)
        elif t == "Channel":
            pinholes.append(el.attrib.get("PinholeSize"))
            modes.append(el.attrib.get("AcquisitionMode") or el.attrib.get("ContrastMethod"))
            unit = el.attrib.get("PinholeSizeUnit", unit)
    return _optics_dict(obj.get("LensNA"), obj.get("Immersion"), settings.get("RefractiveIndex"), obj.get("NominalMagnification"),
                        pinholes, modes, unit)  # fmt: skip


def _ome_optics(path: Path) -> dict[str, Any]:
    import tifffile

    try:
        with tifffile.TiffFile(path) as tf:
            xml = tf.ome_metadata if tf.is_ome else None
    except Exception:  # noqa: BLE001
        return {}
    return _ome_optics_xml(xml) if xml else {}


def _bioio_optics(img: Any) -> dict[str, Any]:
    """The same fields from a BioImage's OME model (CZI, ND2, LIF readers fill it in)."""
    try:
        ome = getattr(img, "ome_metadata", None)
        if ome is None or not getattr(ome, "images", None):
            return {}
        image = ome.images[0]
        objective = None
        settings = getattr(image, "objective_settings", None)
        for inst in getattr(ome, "instruments", None) or []:
            for o in getattr(inst, "objectives", None) or []:
                if objective is None or (settings is not None and getattr(o, "id", None) == getattr(settings, "id", None)):
                    objective = o
        chans = getattr(image.pixels, "channels", None) or []
        unit = _enum_text(getattr(chans[0], "pinhole_size_unit", "µm")) if chans else "µm"
        return _optics_dict(getattr(objective, "lens_na", None), getattr(objective, "immersion", None),
                            getattr(settings, "refractive_index", None), getattr(objective, "nominal_magnification", None),
                            [getattr(c, "pinhole_size", None) for c in chans],
                            [getattr(c, "acquisition_mode", None) for c in chans], unit or "µm")  # fmt: skip
    except Exception:  # noqa: BLE001
        return {}


def read_optics(img: "FluoImage") -> dict[str, Any]:
    """The image's optics with what is missing filled in, for a theoretical PSF: ``na``,
    ``immersion``, ``refractive_index``, ``modality`` ("widefield", "confocal" or "multiphoton"), ``pinhole_au``
    and ``known`` (the keys that came from the file). Unknown NA: 0.8 dry or 1.3 immersion;
    unknown index: from the immersion medium (air when nothing is known)."""
    from vexel.ops.prep.psf import IMMERSION_INDEX

    o = dict(img.optics or {})
    known = sorted(k for k in ("na", "immersion", "refractive_index", "magnification", "pinhole_um", "modality") if k in o)
    imm = str(o.get("immersion", "")).lower()
    n = o.get("refractive_index") or next((v for k, v in IMMERSION_INDEX.items() if k in imm), None)
    na = o.get("na")
    if n is None:
        n = 1.518 if (na or 0) > 1.0 else 1.0
    if na is None:
        na = 1.3 if n > 1.2 else 0.8
    na = min(float(na), 0.98 * float(n))
    modality = o.get("modality") or ("confocal" if o.get("pinhole_um") else "widefield")
    if modality in ("spinning_disk", "confocal"):
        modality = "confocal"
    elif modality not in ("widefield", "multiphoton"):  # light sheet and others: the widefield model
        modality = "widefield"
    pinhole_au = 1.0
    ph = [p for p in (o.get("pinhole_um") or []) if p]
    em = next((e for e in img.emission if e), None) or 520.0
    if ph and o.get("magnification"):  # pinhole in the image plane (µm) → Airy units
        pinhole_au = float(ph[0]) / (1.22 * em / 1000.0 * float(o["magnification"]) / na)
        pinhole_au = float(min(max(pinhole_au, 0.2), 10.0))
    return {"na": float(na), "immersion": imm or ("oil" if n > 1.45 else "water" if n > 1.3 else "air"),
            "refractive_index": float(n), "modality": modality, "pinhole_au": pinhole_au, "known": known}


def _ome_wavelengths(path: Path) -> tuple[list[float | None], list[float | None]]:
    """(excitation, emission) per channel from an OME-TIFF's metadata (empty lists without)."""
    ex, em, _ = _ome_pixel_meta(path)
    return ex, em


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


STACK_LIMIT = 3 * 1024**3  # bytes: a bigger z-stack is only kept as its projection
_STREAM_CHUNK = 256 * 1024**2  # bytes read at a time while projecting a stack that is not kept


def _stream_projection(vol: Any, t: int, how: str) -> tuple[np.ndarray, int, int]:
    """``(C, Y, X)`` projection of time point ``t`` of a ``SpatialVolume`` too big to keep, read a
    few planes at a time (peak memory: the projection and one chunk, not the whole stack), the
    same values as ``_project`` of the whole stack. Returns it, the planes it covers and the
    stack's size in bytes."""
    c, nz, ny, nx = (vol.sizes[a] for a in "CZYX")
    nbytes = c * nz * ny * nx * vol.dtype.itemsize
    if how.isdigit():
        k = min(int(how), nz - 1)
        return vol.read_timepoint(t, slice(k, k + 1))[:, 0], 1, nbytes
    if how not in ("max", "mean"):
        raise ValueError(f"projection must be 'max', 'mean' or a plane number, not {how!r}")
    step = max(1, _STREAM_CHUNK // max(1, c * ny * nx * vol.dtype.itemsize))
    acc: np.ndarray | None = None
    for z0 in range(0, nz, step):
        part = vol.read_timepoint(t, slice(z0, min(nz, z0 + step)))
        if how == "max":
            m = part.max(axis=1)
            acc = m if acc is None else np.maximum(acc, m, out=acc)
        else:
            s = part.sum(axis=1, dtype=np.float64)
            acc = s if acc is None else np.add(acc, s, out=acc)
        del part
    assert acc is not None
    return (acc / nz if how == "mean" else acc), nz, nbytes



def _read_bioio(path: Path, projection: str, *, scene: int | str | None = None, timepoint: int = 0) -> FluoImage:
    try:
        from bioio import BioImage  # type: ignore[import-not-found]
    except ImportError as e:
        raise ImportError(
            f"{path.suffix} files need the microscope-file readers (the fluo-formats extra: bioio, bioio-czi, bioio-nd2, "
            "bioio-lif). Installed as a tool: uv tool install --force \"<the Vexel wheel>[sem,fluo-formats]\" -c <the constraints file>; "
            "from a checkout: uv sync --extra fluo-formats. "
            "Or save the image as OME-TIFF in the microscope software."
        ) from e
    img = BioImage(path)
    scenes = [str(s) for s in (getattr(img, "scenes", None) or [])]
    if scene is not None and hasattr(img, "set_scene"):
        img.set_scene(scene)
    n_t = int(getattr(img.dims, "T", 1)) if hasattr(img, "dims") else 1
    t_idx = min(max(0, int(timepoint)), max(0, n_t - 1))
    data = np.asarray(img.get_image_data("CZYX", T=t_idx))
    names = [str(n) for n in (img.channel_names or [])]
    px = img.physical_pixel_sizes
    pixel = float(px.X) if px is not None and px.X else None
    z_step = float(px.Z) if px is not None and px.Z else None
    ex, em, sig_bits = _bioio_ome_meta(img)
    out = _finish(
        data,
        names,
        pixel,
        str(path),
        projection,
        em,
        {"reader": "bioio", "scene": str(getattr(img, "current_scene", "") or "")},
        excitation=ex,
        z_step=z_step,
        significant_bits=sig_bits,
    )
    out.n_timepoints = n_t
    out.timepoint = t_idx
    out.scenes = scenes
    out.optics = _bioio_optics(img)
    return out


def _bioio_ome_meta(img: Any) -> tuple[list[float | None], list[float | None], int | None]:
    """Extract excitation/emission wavelengths and SignificantBits from BioImage OME metadata when present."""
    ex: list[float | None] = []
    em: list[float | None] = []
    sig_bits: int | None = None
    try:
        ome = getattr(img, "ome_metadata", None)
        if ome is not None and getattr(ome, "images", None):
            pixels = ome.images[0].pixels
            sb = getattr(pixels, "significant_bits", None)
            if sb and int(sb) > 0:
                sig_bits = int(sb)
            for ch in getattr(pixels, "channels", []) or []:
                ev = getattr(ch, "excitation_wavelength", None)
                mv = getattr(ch, "emission_wavelength", None)
                ex.append(float(ev) if ev else None)
                em.append(float(mv) if mv else None)
    except Exception:  # noqa: BLE001
        pass
    return ex, em, sig_bits


def _finish(czyx: np.ndarray, names: list[str], pixel: float | None, source: str, projection: str,
            emission: list[float | None], meta: dict[str, Any], excitation: list[float | None] | None = None,
            z_step: float | None = None, significant_bits: int | None = None,
            projected: tuple[np.ndarray, int, int] | None = None) -> FluoImage:  # fmt: skip
    """``projected``: ``(C, Y, X)``, planes projected and the stack's size in bytes, when the stack
    was projected while reading (``_stream_projection``) and is not kept."""
    dtype = czyx.dtype
    flat, z = _project(np.asarray(czyx), projection) if projected is None else projected[:2]
    chans = np.ascontiguousarray(flat, dtype=np.float32)
    c = chans.shape[0]
    emission = (list(emission) + [None] * c)[:c]
    excitation = (list(excitation or []) + [None] * c)[:c]
    names = [n for n in names][:c]
    names += [f"C{i + 1}" for i in range(len(names), c)]
    for i, n in enumerate(names):  # a generic name ("C1", "Channel:0") with a known wavelength: name it by the wavelength
        if _GENERIC.match(n) and (excitation[i] or emission[i]):
            names[i] = f"{excitation[i]:.0f} nm" if excitation[i] else f"Em {emission[i]:.0f} nm"
    if len(set(names)) != len(names):  # duplicate names: make them unique
        names = [f"{n} ({i + 1})" if names.count(n) > 1 else n for i, n in enumerate(names)]
    colours = assign_colours(names, emission, excitation)
    sat = saturation_level(dtype, float(chans.max()) if chans.size else 0.0, significant_bits=significant_bits)
    if significant_bits is not None:
        meta = {**meta, "significant_bits": int(significant_bits)}
    stack = None
    if projected is not None:
        meta = {**meta, "stack_dropped": f"{projected[2] / 1024**3:.1f} GB"}
    elif z > 1 or (czyx.shape[1] > 1 and projection.isdigit()):
        if czyx.nbytes <= STACK_LIMIT:
            stack = np.asarray(czyx)
            z = czyx.shape[1]
        else:
            meta = {**meta, "stack_dropped": f"{czyx.nbytes / 1024**3:.1f} GB"}
    return FluoImage(channels=chans, names=names, colours=colours, pixel_size=pixel, saturation=sat, source=source,
                     z_planes=z, projection=projection if z > 1 else "", emission=emission, excitation=excitation, meta=meta,
                     stack=stack, z_step=z_step if stack is not None else None)  # fmt: skip


def from_array(data: np.ndarray, names: list[str] | None = None, *, pixel_size: float | None = None,
               axes: str | None = None, projection: str = "max", bit_depth: int | None = None) -> FluoImage:  # fmt: skip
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
    return _finish(a, list(names or []), pixel_size, "", projection, [], {}, significant_bits=bit_depth)


def read(path: str | Path, *, projection: str = "max", pixel_size: float | None = None,
         bit_depth: int | None = None, series: int = 0, scene: int | str | None = None,
         timepoint: int = 0, z_step: float | None = None) -> FluoImage:  # fmt: skip
    """Read a fluorescence image (see the module docstring). ``pixel_size`` in micrometres
    overrides the file's calibration (``z_step``, micrometres between planes, its z spacing); ``bit_depth`` overrides detector significant bits;
    ``series`` / ``scene`` picks an FOV in multi-series files; ``timepoint`` picks a T frame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in BIOIO_SUFFIXES:
        img = _read_bioio(path, projection, scene=scene, timepoint=timepoint)
    else:
        from vexel.readers import open_volume
        from vexel.readers.tiff import TiffReader

        if suffix in {".tif", ".tiff"} and series != 0:
            vol = TiffReader().open(path, series=series)
        else:
            vol = open_volume(path)
        n_t = int(vol.sizes.get("T", 1))
        t_idx = min(max(0, int(timepoint)), max(0, n_t - 1))
        projected = None
        try:
            if vol.nbytes // max(n_t, 1) > STACK_LIMIT and vol.sizes["Z"] > 1:  # too big to keep: project plane by plane
                projected = _stream_projection(vol, t_idx, projection)
                czyx = np.empty((vol.sizes["C"], 0, vol.sizes["Y"], vol.sizes["X"]), vol.dtype)  # only its type and C are used
            else:
                czyx = vol.read_timepoint(t_idx)  # CZYX of this time point only, in one array
        finally:
            vol.close()  # everything needed is read: do not keep the file open (locked on Windows)
        unit = (vol.space_unit or "px").lower()
        pixel = vol.spacing.get("x")
        to_um = {"um": 1.0, "µm": 1.0, "micron": 1.0, "nm": 1e-3, "mm": 1e3}.get(unit)
        pixel = float(pixel) * to_um if pixel and to_um else None
        z_step = vol.spacing.get("z") if vol.sizes["Z"] > 1 else None
        z_step = float(z_step) * to_um if z_step and to_um and pixel else None
        names = list(vol.channel_names or [])
        if not names and czyx.shape[0] == 3 and suffix in {".png", ".jpg", ".jpeg", ".bmp"}:
            names = ["Red", "Green", "Blue"]
        ex, em, sig_bits = _ome_pixel_meta(path) if suffix in {".tif", ".tiff"} else ([], [], None)
        img = _finish(czyx, names, pixel, str(path), projection, em,
                      {"reader": vol.metadata.get("reader", ""), "axes": vol.metadata.get("tiff_axes", ""), "series": series},
                      ex, z_step=z_step, significant_bits=bit_depth if bit_depth is not None else sig_bits,
                      projected=projected)  # fmt: skip
        img.n_timepoints = n_t
        img.timepoint = t_idx
        if suffix in {".tif", ".tiff"}:
            img.optics = _ome_optics(path)
        if img.n_channels == 3 and names == ["Red", "Green", "Blue"]:
            img.colours = ["#ef4444", "#22c55e", "#3b82f6"]
    if bit_depth is not None and suffix in BIOIO_SUFFIXES:
        img.saturation = float(2 ** int(bit_depth) - 1)
    if pixel_size is not None:
        if pixel_size <= 0:
            raise ValueError("pixel size must be positive")
        img.pixel_size = float(pixel_size)
    if z_step is not None and z_step > 0 and (img.stack is not None or img.z_planes > 1):
        img.z_step = float(z_step)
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


__all__ = ["BIOIO_SUFFIXES", "SUFFIXES", "FluoImage", "assign_colours", "bit_depth_unknown", "likely_bit_depth", "colour_for", "read_optics", "wavelength_of", "wavelength_text", "from_array", "read", "saturation_level", "write_ome_tiff"]
