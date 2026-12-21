"""Device routing and memory-watermark based block sizing."""

from __future__ import annotations

import os
from typing import Any

GIB = 1024**3
_ASSUMED_TOTAL = 16 * GIB  # minimum supported spec, used when the OS cannot be queried


def total_memory_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return _ASSUMED_TOTAL


def memory_budget_bytes(fraction: float = 0.10, cap: int = 2 * GIB) -> int:
    """Bytes one executor block may hold in memory."""
    return int(min(total_memory_bytes() * fraction, cap))


def plan_block_frames(frame_nbytes: int, n_arrays: int, *, multiple: int = 1, budget: int | None = None) -> int:
    """How many frames to process per block.

    ``n_arrays`` counts every per-frame array alive at once (inputs, float temporaries,
    outputs). The result is a positive multiple of ``multiple`` so that block writes
    stay aligned with on-disk chunks.
    """
    budget = memory_budget_bytes() if budget is None else budget
    frames = max(1, budget // max(1, frame_nbytes * max(1, n_arrays)))
    return max(multiple, (frames // multiple) * multiple)


def select_device(prefer: str | None = None) -> str:
    """CUDA / MPS / CPU, in that order. Phase 1 operators are CPU-only; this is recorded
    in provenance and used by later GPU operators."""
    if prefer:
        return prefer
    try:
        import torch  # optional
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


PREFERRED_ORT_PROVIDERS = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "CPUExecutionProvider",
)


def ort_available_providers() -> list[str]:
    """Return available ONNX Runtime execution providers ranked fastest-first (always ending in CPU)."""
    try:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return ["CPUExecutionProvider"]
    ranked = [p for p in PREFERRED_ORT_PROVIDERS if p in avail]
    if "CPUExecutionProvider" not in ranked:
        ranked.append("CPUExecutionProvider")
    return ranked


def run_with_ort_fallback(
    exec_fn: Any,
    *,
    preferred_providers: list[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run ``exec_fn(provider)`` on ranked hardware EPs, falling back cleanly to CPU on error or NaN.

    Returns ``(result, provenance_meta)`` with ``provider_used`` and ``fallback_reason``.
    """
    import numpy as np

    providers = list(preferred_providers) if preferred_providers is not None else ort_available_providers()
    if "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")

    last_err: str | None = None
    for idx, prov in enumerate(providers):
        try:
            out = exec_fn(prov)
            arr = np.asarray(out)
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"{prov} produced non-finite (NaN/Inf) output")
            return out, {
                "provider_used": prov,
                "attempted": providers[: idx + 1],
                "fallback": idx > 0,
                "fallback_reason": last_err,
            }
        except Exception as e:  # noqa: BLE001
            last_err = f"{prov}: {type(e).__name__}: {e}"
            if prov == "CPUExecutionProvider":
                raise
    raise RuntimeError(f"All ONNX Runtime providers failed: {last_err}")
