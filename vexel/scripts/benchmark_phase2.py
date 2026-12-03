#!/usr/bin/env python3
"""Standalone runner for the Vexel Phase 2 Deep Learning remote performance benchmark.

Example usage on a remote CUDA/MPS/CPU workstation:
    uv run --extra train --extra sem python scripts/benchmark_phase2.py \\
        --device auto --archs unet_xs unet_s --epochs 20 --sizes 512 1024 2048 \\
        --json-out benchmark_phase2_report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vexel.train.benchmark import format_benchmark_report, run_benchmark


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Vexel Phase 2 Multi-ROI U-Net & ONNX Performance Benchmark")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--archs", nargs="+", default=["unet_xs", "unet_s"], choices=["unet_xs", "unet_s", "unet_m"])
    ap.add_argument("--modes", nargs="+", default=["scratch", "freeze_lora"], choices=["scratch", "freeze_lora"])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--patch-size", type=int, default=160)
    ap.add_argument("--sizes", nargs="+", type=int, default=[512, 1024], help="Inference image sizes (px)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON metrics")
    args = ap.parse_args(argv)

    report = run_benchmark(
        archs=tuple(args.archs),
        modes=tuple(args.modes),
        epochs=args.epochs,
        patch_size=args.patch_size,
        infer_sizes=tuple(args.sizes),
        device=args.device,
        seed=args.seed,
        out_json=args.json_out,
    )
    print(format_benchmark_report(report))
    if args.json_out:
        print(f"\nSaved JSON report -> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
