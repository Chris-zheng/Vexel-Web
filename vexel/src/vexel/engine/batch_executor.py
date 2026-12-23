"""Batch executor: runs a frozen recipe over a recorded acquisition with bounded memory.

Execution is staged. Each step's array outputs are computed block by block (block size
from the memory watermark) and written to a scratch Zarr store, then handed to later
steps as lazy arrays. Nothing is computed twice, memory stays bounded regardless of
video length, and intermediates can be kept for inspection.

Phase 1 handles 2-D time series (one channel and z-plane selected by the recipe);
``volume``-scope operators are accepted by the registry but not executed yet.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import dask
import dask.array as da
import imageio.v3 as iio
import numpy as np
import pandas as pd
import zarr
from skimage.segmentation import mark_boundaries

from vexel.core.device import plan_block_frames, select_device
from vexel.core.volume import SpatialVolume
from vexel.engine import provenance as prov
from vexel.engine.corrections import Corrections, apply_label_edits, apply_table_edits
from vexel.engine.qc import QCGateError, Violation, aggregate_frames, evaluate
from vexel.engine.recipe import SOURCE, Recipe, Step
from vexel.ops.registry import Context, Kind, OpResult, OpSpec, Scope, get_op
from vexel.plugins import model_record

_CHUNK_BYTES = 16 * 1024**2
_IN_MEMORY_LIMIT_BYTES = 64 * 1024**2
_RUN_MARKERS = ("provenance.json", "recipe.json")
_ARRAY_KINDS = (Kind.IMAGE, Kind.LABELS, Kind.MASK, Kind.HEIGHTMAP)
_MAX_BLOCK_FRAMES = 128  # keeps progress reporting and cancellation responsive
Progress = Callable[[str], None]
# (step_id, step_number starting at 1, n_steps, done, total). Raising from it aborts the run.
Tick = Callable[[str, int, int, int, int], None]


@dataclass
class RunResult:
    out_dir: Path
    recipe: Recipe
    status: str
    summary: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    provenance: dict[str, Any]
    violations: list[Violation] = field(default_factory=list)

    @property
    def result_digest(self) -> str:
        return self.provenance["result_digest"]


def _prepare_out_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        is_run = any((out_dir / m).exists() for m in _RUN_MARKERS)
        if not overwrite:
            raise FileExistsError(f"{out_dir} is not empty; choose another output directory or pass overwrite")
        if not is_run:
            raise FileExistsError(f"{out_dir} is not empty and is not a previous vexel run; refusing to overwrite it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


class _ArrayWriter:
    """Writes a ``(T, ...)`` array block by block into a scratch Zarr store."""

    def __init__(self, path: Path, n_frames: int) -> None:
        self.path = path
        self.n_frames = n_frames
        self._array: Any = None

    @staticmethod
    def chunk_frames(frame_nbytes: int) -> int:
        return max(1, _CHUNK_BYTES // max(1, frame_nbytes))

    def write(self, start: int, block: np.ndarray) -> None:
        if self._array is None:
            frame_shape = block.shape[1:]
            ct = min(self.n_frames, self.chunk_frames(block[0].nbytes))
            self._array = zarr.create_array(
                store=str(self.path), shape=(self.n_frames, *frame_shape), chunks=(ct, *frame_shape), dtype=block.dtype, overwrite=True
            )
        self._array[start : start + len(block)] = block

    def lazy(self) -> da.Array:
        if self._array is None:
            raise RuntimeError(f"nothing was written to {self.path}")
        return da.from_zarr(str(self.path))


class _MemoryArrayWriter:
    """In-memory fast-path writer for single-frame (e.g. SEM) or small acquisitions.
    Produces the exact same ``(T, ...)`` lazy dask array interface without Zarr disk I/O."""

    def __init__(self, n_frames: int) -> None:
        self.n_frames = n_frames
        self._array: np.ndarray | None = None

    def write(self, start: int, block: np.ndarray) -> None:
        if self._array is None:
            self._array = np.empty((self.n_frames, *block.shape[1:]), dtype=block.dtype)
        self._array[start : start + len(block)] = block

    def lazy(self) -> da.Array:
        if self._array is None:
            raise RuntimeError("nothing was written to memory array")
        return da.from_array(self._array, chunks=(min(self.n_frames, 16), *self._array.shape[1:]))


def _should_use_memory(n_frames: int, frame_shape: tuple[int, ...], in_memory: bool | None) -> bool:
    if in_memory is not None:
        return in_memory
    if n_frames == 1:
        return True
    est_bytes = n_frames * int(np.prod(frame_shape)) * 4
    return est_bytes <= _IN_MEMORY_LIMIT_BYTES


def _block_frames(frame_shape: tuple[int, ...], n_arrays: int) -> int:
    frame_nbytes = int(np.prod(frame_shape)) * 4  # sized for float32 working copies
    multiple = _ArrayWriter.chunk_frames(frame_nbytes)
    frames = plan_block_frames(frame_nbytes, n_arrays, multiple=multiple)
    return min(frames, max(multiple, (_MAX_BLOCK_FRAMES // multiple) * multiple))


def _check_outputs(spec: OpSpec, result: OpResult) -> None:
    if not isinstance(result, OpResult):
        raise TypeError(f"{spec.name} must return OpResult, got {type(result).__name__}")
    if set(result.outputs) != set(spec.outputs):
        raise ValueError(f"{spec.name} returned {sorted(result.outputs)} but declares {sorted(spec.outputs)}")


def _run_frame_step(
    spec: OpSpec,
    params: Any,
    inputs: dict[str, da.Array],
    ctx: Context,
    scratch: Path,
    step_id: str,
    pool: ThreadPoolExecutor,
    tick: Callable[[int, int], None],
    label_edits: dict[str, dict[int, list[Any]]] | None = None,
    edit_log: list[dict[str, Any]] | None = None,
    use_memory: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    names = list(inputs)
    n = ctx.n_frames
    writers: dict[str, Any] = {
        o: (_MemoryArrayWriter(n) if use_memory else _ArrayWriter(scratch / f"{step_id}.{o}.zarr", n))
        for o, k in spec.outputs.items()
        if k in _ARRAY_KINDS
    }
    table_parts: dict[str, list[pd.DataFrame]] = {o: [] for o, k in spec.outputs.items() if k is Kind.TABLE}
    geom_parts: dict[str, list[Any]] = {o: [] for o, k in spec.outputs.items() if k in (Kind.GEOMETRY, Kind.ROI)}
    summary_parts: dict[str, list[dict[str, Any]]] = {o: [] for o, k in spec.outputs.items() if k is Kind.SUMMARY}
    if summary_parts and n > 1:
        raise ValueError(f"{spec.name}: frame-scope operators cannot output summaries on multi-frame inputs ({list(summary_parts)})")
    qc_rows: list[dict[str, float]] = []
    block = _block_frames(ctx.frame_shape, len(inputs) + len(spec.outputs) + 4)

    for start in range(0, n, block):
        stop = min(n, start + block)
        blocks = dask.compute(*[inputs[k][start:stop] for k in names])

        def one(i: int) -> OpResult:
            result = spec.fn(params, ctx.for_frame(start + i), **{k: b[i] for k, b in zip(names, blocks)})
            _check_outputs(spec, result)
            return result

        results = list(pool.map(one, range(stop - start)))
        for o in writers:  # human corrections to this step's labels, before anyone reads them
            for t, edits in (label_edits or {}).get(f"{step_id}.{o}", {}).items():
                if start <= t < stop:
                    fixed, status = apply_label_edits(results[t - start].outputs[o], edits)
                    results[t - start].outputs[o] = fixed
                    if edit_log is not None:
                        edit_log.extend({"edit": e.model_dump(mode="json"), "status": st} for e, st in zip(edits, status))
        for o, writer in writers.items():
            writer.write(start, np.stack([r.outputs[o] for r in results]))
        for o, parts in table_parts.items():
            for i, r in enumerate(results):
                t = r.outputs[o]
                if len(t):
                    t = t.copy()
                    t.insert(0, "frame", start + i)
                    parts.append(t)
                elif not parts:
                    empty = t.copy()
                    empty.insert(0, "frame", pd.Series(dtype=np.int64))
                    parts.append(empty)
        for o, parts in geom_parts.items():
            for i, r in enumerate(results):
                parts.append({"frame": start + i, "data": r.outputs[o]})
        for o, parts in summary_parts.items():
            for r in results:
                parts.append(r.outputs[o])
        qc_rows.extend(r.qc for r in results)
        tick(stop, n)

    outputs: dict[str, Any] = {o: w.lazy() for o, w in writers.items()}
    for o, parts in table_parts.items():
        non_empty = [p for p in parts if len(p)]
        outputs[o] = pd.concat(non_empty, ignore_index=True) if non_empty else parts[0]
    for o, parts in geom_parts.items():
        outputs[o] = parts[0]["data"] if n == 1 and parts else parts
    for o, parts in summary_parts.items():
        outputs[o] = parts[0] if parts else {}
    return outputs, aggregate_frames(qc_rows)


def _run_window_step(
    spec: OpSpec,
    params: Any,
    inputs: dict[str, Any],
    ctx: Context,
    scratch: Path,
    step_id: str,
    tick: Callable[[int, int], None],
    use_memory: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
    result = spec.fn(params, ctx, **inputs)
    _check_outputs(spec, result)
    outputs: dict[str, Any] = {}
    for o, kind in spec.outputs.items():
        value = result.outputs[o]
        if kind in _ARRAY_KINDS:
            lazy = value if isinstance(value, da.Array) else da.from_array(np.asarray(value), chunks=(1, -1, -1))
            if lazy.shape[0] != ctx.n_frames:
                raise ValueError(f"{spec.name}: output {o!r} has {lazy.shape[0]} frames, expected {ctx.n_frames}")
            writer: Any = _MemoryArrayWriter(ctx.n_frames) if use_memory else _ArrayWriter(scratch / f"{step_id}.{o}.zarr", ctx.n_frames)
            block = _block_frames(lazy.shape[1:], 4)
            for start in range(0, ctx.n_frames, block):
                writer.write(start, np.asarray(lazy[start : start + block].compute()))
                tick(min(ctx.n_frames, start + block), ctx.n_frames)
            outputs[o] = writer.lazy()
        else:
            outputs[o] = value
    return outputs, dict(result.qc)


def _write_review(image: da.Array, labels: da.Array, n_frames: int, folder: Path, marks: da.Array | None = None) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    total = image.shape[0]
    picks = np.unique(np.linspace(0, total - 1, min(total, n_frames)).round().astype(int))
    written = []
    for t in picks:
        img, lab = dask.compute(image[t], labels[t])
        img = np.asarray(img, dtype=np.float32)
        lo, hi = np.percentile(img, (1, 99))
        overlay = _overlay(img, np.asarray(lab), np.asarray(marks[t].compute()) if marks is not None else None, lo, hi)
        path = folder / f"frame_{int(t):06d}.png"
        iio.imwrite(path, (overlay * 255).round().astype(np.uint8))
        written.append(path)
    return written


def _overlay(img: np.ndarray, lab: np.ndarray, marks: np.ndarray | None, lo: float, hi: float) -> np.ndarray:
    gray = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    out = mark_boundaries(np.dstack([gray] * 3), lab, color=(1.0, 0.15, 0.15), mode="thick")
    if marks is not None:
        out = mark_boundaries(out, marks, color=(1.0, 0.85, 0.0), mode="outer")
    return out


def _write_flag_crops(
    image: da.Array, labels: da.Array, marks: da.Array | None, flags: pd.DataFrame, limit: int, folder: Path
) -> list[Path]:
    """One enlarged crop per flagged object, centred on it, named by track and frame."""
    if flags.empty or limit == 0:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    sample = np.asarray(image[:: max(1, image.shape[0] // 16)].compute(), dtype=np.float32)
    lo, hi = np.percentile(sample, (1, 99))  # one contrast for all crops, so they compare
    h, w = image.shape[1:]
    written = []
    for row in flags.head(limit).itertuples(index=False):
        t = int(row.frame)
        half = int(max(24, 1.2 * float(row.diameter_px)))
        cy, cx = int(round(row.centroid_y_px)), int(round(row.centroid_x_px))
        y0, y1, x0, x1 = max(0, cy - half), min(h, cy + half), max(0, cx - half), min(w, cx + half)
        img, lab = dask.compute(image[t, y0:y1, x0:x1], labels[t, y0:y1, x0:x1])
        mk = np.asarray(marks[t, y0:y1, x0:x1].compute()) if marks is not None else None
        crop = _overlay(np.asarray(img), np.asarray(lab), mk, lo, hi)
        scale = max(1, int(np.ceil(160 / max(crop.shape[:2]))))
        crop = np.repeat(np.repeat(crop, scale, axis=0), scale, axis=1)
        path = folder / f"track{int(row.track_id):05d}_frame{t:06d}.png"
        iio.imwrite(path, (crop * 255).round().astype(np.uint8))
        written.append(path)
    return written


def _finite(metrics: dict[str, float]) -> dict[str, float | None]:
    return {k: (float(v) if math.isfinite(v) else None) for k, v in sorted(metrics.items())}


def channel_names(volume: SpatialVolume, sources: dict[str, int]) -> tuple[tuple[str, str], ...]:
    """(recipe source, the file's name of that channel) for every channel the recipe reads."""
    names = list(getattr(volume, "channel_names", None) or [])
    return tuple((ref, str(names[i]) if i < len(names) else f"ch{i}") for ref, i in sources.items())


def run_recipe(
    recipe: Recipe,
    volume: SpatialVolume,
    out_dir: str | Path,
    *,
    overwrite: bool = False,
    keep_intermediates: bool = False,
    max_frames: int | None = None,
    first_frame: int = 0,
    workers: int | None = None,
    hash_input: bool = True,
    progress: Progress | None = None,
    tick: Tick | None = None,
    report: bool = True,
    corrections: Corrections | None = None,
    in_memory: bool | None = None,
) -> RunResult:
    """Resolve and execute ``recipe`` on ``volume``; write tables, summary, review overlays
    and provenance into ``out_dir``. ``first_frame`` and ``max_frames``: only that part of the
    recording (帧范围); the run's frames are numbered from 0 there, and the provenance records
    where it starts (``input.frames_start``)."""
    say = progress or (lambda _msg: None)
    resolved = recipe.resolve()
    specs = {s.id: get_op(s.op) for s in resolved.steps}
    has_volume_steps = any(specs[s.id].scope is Scope.VOLUME for s in resolved.steps)

    n_channels, n_z = volume.sizes["C"], volume.sizes["Z"]
    for ref, index in resolved.input.sources().items():
        if index >= n_channels:
            what = "source" if ref == SOURCE else f"{ref} (input.channels.{ref.split('.', 1)[1]})"
            raise ValueError(
                f"recipe reads channel {index} as {what}, but the data has {n_channels} channel(s), numbered from 0"
            )
    if isinstance(resolved.input.z, int) and resolved.input.z >= n_z:
        raise ValueError(f"recipe reads z-plane {resolved.input.z}, but the data has {n_z} plane(s), numbered from 0")

    out_dir = Path(out_dir)
    _prepare_out_dir(out_dir, overwrite)
    scratch = out_dir / "scratch"
    scratch.mkdir()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    if has_volume_steps:
        # Expose full (Z, Y, X) stack per channel at t=0 for Scope.VOLUME steps
        sources = {ref: volume.data[0, index] for ref, index in resolved.input.sources().items()}
    else:
        sources = {ref: volume.frames(index, resolved.input.z) for ref, index in resolved.input.sources().items()}
        if first_frame:
            sources = {ref: frames[int(first_frame):] for ref, frames in sources.items()}
        if max_frames is not None:
            sources = {ref: frames[:max_frames] for ref, frames in sources.items()}
    source = sources[SOURCE]
    if source.shape[0] == 0:
        raise ValueError("input has no frames")
    ctx = Context(
        frame_shape=(int(source.shape[-2]), int(source.shape[-1])),
        n_frames=int(source.shape[0]),
        spacing_yx=(volume.spacing["y"], volume.spacing["x"]),
        space_unit=volume.space_unit,
        frame_interval=volume.spacing["t"],
        time_unit=volume.time_unit,
        seed=resolved.seed,
        channel_names=channel_names(volume, resolved.input.sources()),
        spacing_z=volume.spacing["z"] if "z" in getattr(volume, "_explicit_axes", ()) else None,
        crop_rows=volume.metadata.get("crop_rows"),
    )
    prov.write_json(out_dir / "recipe.json", resolved.model_dump(mode="json"))

    values: dict[str, Any] = dict(sources)
    kinds = resolved.kinds()
    step_records: list[dict[str, Any]] = []
    violations: list[Violation] = []
    status = "completed"
    stop_error: QCGateError | None = None
    workers = workers or min(8, os.cpu_count() or 1)
    label_edits = corrections.label_edits() if corrections else {}
    table_edits = corrections.table_edits() if corrections else {}
    edit_log: list[dict[str, Any]] = []
    if corrections:
        known = set(resolved.kinds())
        unknown = sorted({e.target for e in corrections.edits} - known)
        if unknown:
            raise ValueError(f"corrections refer to values this recipe does not produce: {unknown}")

    use_memory = _should_use_memory(ctx.n_frames, ctx.frame_shape, in_memory) and not keep_intermediates
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, step in enumerate(resolved.steps, 1):
            spec = specs[step.id]
            say(f"[{i}/{len(resolved.steps)}] {step.id}: {spec.name} ({spec.scope.value})")
            params = spec.params.model_validate(step.params)
            inputs = {name: values[ref] for name, ref in step.inputs.items()}
            ts = time.perf_counter()

            def step_tick(done: int, total: int, _id: str = step.id, _i: int = i) -> None:
                if tick is not None:
                    tick(_id, _i, len(resolved.steps), done, total)

            step_tick(0, 1)
            if spec.scope is Scope.FRAME:
                outputs, metrics = _run_frame_step(spec, params, inputs, ctx, scratch, step.id, pool, step_tick, label_edits, edit_log, use_memory=use_memory)
            elif spec.scope is Scope.VOLUME:
                res_vol = spec.fn(params, ctx, **inputs)
                _check_outputs(spec, res_vol)
                outputs = dict(res_vol.outputs)
                metrics = dict(res_vol.qc)
            else:
                outputs, metrics = _run_window_step(spec, params, inputs, ctx, scratch, step.id, step_tick, use_memory=use_memory)
            step_tick(1, 1)
            for name, value in outputs.items():
                ref = f"{step.id}.{name}"
                if ref in table_edits and isinstance(value, pd.DataFrame):
                    tables_now = {r: v for r, v in values.items() if isinstance(v, pd.DataFrame)}
                    value, applied = apply_table_edits(value, table_edits[ref], tables_now)
                    edit_log.extend({"edit": e.model_dump(mode="json"), "status": st} for e, st in zip(table_edits[ref], applied))
                values[ref] = value
            failed = evaluate(step.id, metrics, step.qc)
            violations.extend(failed)
            step_records.append(
                {
                    "id": step.id,
                    "op": spec.name,
                    "op_version": spec.version,
                    "scope": spec.scope.value,
                    "duration_s": round(time.perf_counter() - ts, 4),
                    "qc": _finite(metrics),
                    "qc_violations": [v.to_json() for v in failed],
                    **({"model": m} if (m := model_record(params, spec)) else {}),
                }
            )
            for v in failed:
                say(f"    ! {v.message()}")
            stops = [v for v in failed if v.on_fail == "stop"]
            if stops:
                status = "stopped_by_qc"
                stop_error = QCGateError("; ".join(v.message() for v in stops))
                break

    # -- deliverables ----------------------------------------------------------------
    tables = {ref: v for ref, v in values.items() if kinds.get(ref) is Kind.TABLE}
    summary = {ref: v for ref, v in values.items() if kinds.get(ref) is Kind.SUMMARY}
    geometries = {ref: v for ref, v in values.items() if kinds.get(ref) is Kind.GEOMETRY}
    files: dict[str, Path] = {}
    (out_dir / "tables").mkdir()
    for ref, table in tables.items():
        path = out_dir / "tables" / f"{ref}.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        files[f"tables/{ref}.csv"] = path
    prov.write_json(out_dir / "summary.json", _json_safe(summary))
    files["summary.json"] = out_dir / "summary.json"
    if geometries:
        prov.write_json(out_dir / "geometries.json", _json_safe(geometries))
        files["geometries.json"] = out_dir / "geometries.json"

    review_files: list[Path] = []
    flag_files: list[Path] = []
    rv = resolved.review
    if rv and rv.image in values and rv.labels in values:
        marks = values.get(rv.marks) if rv.marks else None
        review_files = _write_review(values[rv.image], values[rv.labels], rv.n_frames, out_dir / "review", marks)
        if rv.flags and rv.flags in values:
            flag_files = _write_flag_crops(
                values[rv.image], values[rv.labels], marks, values[rv.flags], rv.max_flags, out_dir / "review" / "flags"
            )

    if keep_intermediates:
        intermediates = sorted(p.name for p in scratch.iterdir())
    else:
        intermediates = []
        values.clear()
        shutil.rmtree(scratch, ignore_errors=True)

    per_file, result_digest = prov.digest_files(files)
    input_record: dict[str, Any] = volume.describe()
    input_record.update(
        {
            "channel": resolved.input.channel,
            "channels": dict(resolved.input.channels),
            "z": resolved.input.z,
            "frames_used": ctx.n_frames,
        }
    )
    if first_frame and not has_volume_steps:
        input_record["frames_start"] = int(first_frame)  # 帧范围: the run's frame 0 is this frame of the recording
    if hash_input and volume.source and Path(volume.source).exists():
        say("hashing input")
        digest, size = prov.sha256_path(Path(volume.source))
        input_record.update({"sha256": digest, "bytes": size})
    from vexel.modules import for_recipe

    env = prov.environment()
    record = {
        # the keys every module's run record has (engine.provenance.run_record); the rest is batch detail
        "schema": prov.RUN_RECORD_SCHEMA,
        "module": for_recipe(resolved).id,
        "inputs": [{"name": "input", "file": str(volume.source or ""), "sha256": input_record.get("sha256"), "bytes": input_record.get("bytes")}],
        "settings_sha256": resolved.digest(),
        "software": env,
        "status": status,
        "started_at": started.isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - t0, 3),
        "recipe": {"name": resolved.name, "sha256": resolved.digest()},
        "seed": resolved.seed,
        "device": select_device(),
        "input": input_record,
        "environment": env,  # the older name, kept for existing readers
        "steps": step_records,
        "outputs": per_file,
        "review": [p.name for p in review_files],
        "review_flags": [p.name for p in flag_files],
        "intermediates": intermediates,
        "result_digest": result_digest,
    }
    if corrections:
        record["corrections"] = {
            "sha256": corrections.digest(),
            "base": corrections.base,
            "n_edits": len(corrections.edits),
            "n_applied": sum(1 for x in edit_log if x["status"] == "applied"),
            "edits": edit_log,
        }
    prov.write_json(out_dir / "provenance.json", record)
    if report:
        from vexel.report import write_report

        try:  # the report is a view of the files above; failing to draw it must not lose them
            write_report(out_dir)
        except Exception as e:  # noqa: BLE001
            say(f"report not written: {type(e).__name__}: {e}")
    if stop_error is not None:
        raise stop_error
    return RunResult(out_dir, resolved, status, summary, tables, record, violations)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value
