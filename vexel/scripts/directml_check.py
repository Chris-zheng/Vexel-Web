"""DirectML on Windows (docs/plan_dl_platform.md D4): does an exported Vexel model run with
ONNX Runtime's DirectML provider, give the same result as the CPU, and how long does it take?

    python scripts/directml_check.py <exported model folder> [--size 1024] [--out result.json]

Prints a JSON report. Exit 1 only when DirectML ran and its result differs from the CPU's
(probability maps by more than the import tolerance, or other object counts); a computer without
DirectML (no ``onnxruntime-directml``, no DirectX 12 device) is reported, not failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    import onnxruntime as ort

    from vexel.runtime.instances import OnnxInstanceModel, normalise, to_instances
    from vexel.runtime.model_store import TOLERANCE
    from vexel.train.tasks import TASKS

    card = json.loads((Path(a.model) / "card.json").read_text(encoding="utf-8"))
    task = next((t for t in TASKS.values() if t.model_id == card["id"]), TASKS["sem_particles"])
    img, _ = task.sample(a.size, 4242)
    x = normalise(img)
    areas = card["output"].get("min_area_px") or list(task.min_area)
    report: dict = {"onnxruntime": ort.__version__, "providers": ort.get_available_providers(), "size": a.size, "model": card["id"]}

    def timed(providers: list[str]) -> tuple[np.ndarray, float, list[str]]:
        m = OnnxInstanceModel(str(Path(a.model) / "model.onnx"), tile=512, overlap=48, device="cpu")
        m.session = ort.InferenceSession(str(Path(a.model) / "model.onnx"), providers=providers)
        m.maps(x[..., :256, :256])  # warm-up (DirectML compiles its graph on the first run)
        t0 = time.perf_counter()
        out = m.maps(x)
        return out, time.perf_counter() - t0, m.session.get_providers()

    cpu, t_cpu, _ = timed(["CPUExecutionProvider"])
    report["cpu_seconds"] = round(t_cpu, 3)
    counts = lambda maps: [int(to_instances(maps[3 * k : 3 * k + 3], min_area=int(areas[k])).max()) for k in range(len(areas))]  # noqa: E731
    report["cpu_objects"] = counts(cpu)
    status = 0
    if "DmlExecutionProvider" not in report["providers"]:
        report["directml"] = "not available (install onnxruntime-directml on Windows with a DirectX 12 device)"
    else:
        try:
            dml, t_dml, used = timed(["DmlExecutionProvider", "CPUExecutionProvider"])
            diff = float(np.abs(dml - cpu).max())
            report |= {"directml": "ran", "providers_used": used, "dml_seconds": round(t_dml, 3), "speedup": round(t_cpu / t_dml, 2),
                       "max_difference": round(diff, 5), "dml_objects": counts(dml)}  # fmt: skip
            if diff > TOLERANCE or report["dml_objects"] != report["cpu_objects"]:
                report["verdict"] = "DIFFERENT from the CPU: do not use DirectML for this model"
                status = 1
            else:
                report["verdict"] = "same result as the CPU"
        except Exception as e:  # noqa: BLE001 - reported
            report["directml"] = f"failed: {type(e).__name__}: {e}"
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
