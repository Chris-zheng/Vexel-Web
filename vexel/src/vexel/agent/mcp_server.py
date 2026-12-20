"""MCP server: Vexel's operator registry and recipe engine for AI assistants.

Run with ``vexel mcp`` (stdio). An assistant (Claude Desktop, Claude Code, any MCP client)
can then list operators and recipes, fingerprint data, ask the planner for a recipe draft,
run a recipe, and read results. Everything runs locally; data never leaves the machine
through this server. Planning and running write only into the output folders named.

Tools that only read are marked read-only; ``run_analysis`` writes a run folder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

INSTRUCTIONS = """Vexel analyses microfluidic droplet recordings and SEM images with validated, reproducible recipes.
Droplets: probe_data (what is in the file) -> plan_analysis (recipe draft, tried on the first
frames; show its reasons and status to the user) -> run_analysis once the user agrees ->
read_results.
SEM images: sem_calibrate (pixel size; a calibration read from the data bar needs the user's
confirmation) -> sem_plan (what the image shows and a tried measurement plan; show its reasons
and status) -> sem_analyze (apply=True only once the user agrees; or name a recipe) -> report
the values as given, with their edge definition and warnings.
Results come from deterministic operators; never estimate or adjust a value yourself."""


def build_server() -> Any:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("vexel", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    def list_recipes() -> dict:
        """Built-in analysis recipes: name and what each measures."""
        from vexel.engine import Recipe
        from vexel.packs import builtin_recipes

        return {"recipes": [{"name": n, "description": Recipe.from_json(t).description} for n, t in builtin_recipes().items()]}

    @server.tool(annotations=read_only)
    def show_recipe(name: str) -> dict:
        """A recipe (built-in name or JSON file path) with every parameter made explicit."""
        from vexel.engine import Recipe

        return Recipe.load(name).resolve().model_dump(mode="json")

    @server.tool(annotations=read_only)
    def list_operators() -> dict:
        """Registered operators: scope, typed inputs and outputs, parameters with defaults."""
        from vexel.ops import list_ops

        return {"operators": [o.describe() for o in list_ops()]}

    @server.tool(annotations=read_only)
    def probe_data(path: str, pixel_size_um: float | None = None, frame_interval_s: float | None = None) -> dict:
        """Fingerprint a recording without changing it: size, calibration, noise, motion,
        droplet size and count, cells inside droplets, which channel is fluorescence."""
        from vexel.agent.probe import probe
        from vexel.readers import open_volume

        fp = probe(open_volume(path, pixel_size=pixel_size_um, frame_interval=frame_interval_s))
        return fp.to_json()

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    def plan_analysis(path: str, goal: str = "", out_dir: str | None = None, trial: bool = True,
                      pixel_size_um: float | None = None, frame_interval_s: float | None = None) -> dict:  # fmt: skip
        """Draft a recipe for a recording and a goal in words (e.g. "cells per droplet",
        "ddPCR positive fraction"), check it on the first few hundred frames, and write
        plan.json and recipe.json to out_dir. Status: ready, check (QC warnings) or
        needs_user. The plan is a draft: show the reasons to the user before running it."""
        from vexel.agent.memory import RecipeMemory
        from vexel.agent.planner import make_plan
        from vexel.readers import open_volume

        volume = open_volume(path, pixel_size=pixel_size_um, frame_interval=frame_interval_s)
        plan = make_plan(volume, goal, memory=RecipeMemory(), trial=trial)
        out = Path(out_dir) if out_dir else Path(path).parent / f"{Path(path).name.split('.')[0]}_vexel" / "plan"
        recipe_path = plan.save(out)
        return {"status": plan.status, "recipe": plan.base, "settings": plan.overrides, "reasons": plan.reasons,
                "recipe_path": str(recipe_path), "planner": plan.planner, "model": plan.model,
                "trials": [{"change": a.change, "metrics": a.metrics, "qc_warnings": a.violations, "failure": a.failure} for a in plan.attempts]}  # fmt: skip

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    def run_analysis(path: str, recipe: str, out_dir: str, settings: dict | None = None, max_frames: int | None = None,
                     pixel_size_um: float | None = None, frame_interval_s: float | None = None) -> dict:  # fmt: skip
        """Run a recipe (built-in name or recipe.json path, e.g. from plan_analysis) on a
        recording; writes tables, summary, report and provenance into out_dir (a new folder)."""
        from vexel.engine import Recipe, run_recipe
        from vexel.readers import open_volume

        r = Recipe.load(recipe)
        if settings:
            r = r.with_overrides(settings)
        result = run_recipe(r, open_volume(path, pixel_size=pixel_size_um, frame_interval=frame_interval_s), out_dir,
                            max_frames=max_frames, hash_input=False)  # fmt: skip
        return {"run_dir": str(result.out_dir), "status": result.status, "summary": json.loads((result.out_dir / "summary.json").read_text(encoding="utf-8")),
                "qc_warnings": [v.message() for v in result.violations], "report": str(result.out_dir / "report.html")}  # fmt: skip

    @server.tool(annotations=read_only)
    def read_results(run_dir: str) -> dict:
        """Summary, QC warnings and provenance highlights of a finished run."""
        run = Path(run_dir)
        prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        warnings = [f"{s['id']}.{v['metric']}" for s in prov.get("steps", []) for v in s.get("qc_violations", [])]
        return {"summary": json.loads((run / "summary.json").read_text(encoding="utf-8")), "status": prov.get("status"),
                "recipe": prov.get("recipe"), "result_digest": prov.get("result_digest"), "qc_warnings": warnings,
                "corrections": (prov.get("corrections") or {}).get("n_applied"), "report": str(run / "report.html")}  # fmt: skip

    # -- SEM -------------------------------------------------------------------------------------

    @server.tool(annotations=read_only)
    def sem_calibrate(path: str) -> dict:
        """Pixel size of an SEM image: from the instrument's metadata, else from the data bar's
        scale bar (text recognition; then it needs the user's confirmation in the SEM window or
        with `vexel sem calibrate --confirm`). Never guessed: ok is false with a reason."""
        from vexel.packs.sem.calibrate import for_file

        cal = for_file(path)
        return {"ok": cal.ok, "pixel_size_m": cal.pixel_size, "source": cal.source, "confirmed": cal.confirmed,
                "needs_confirmation": cal.needs_confirmation, "describe": cal.describe(), "crop_rows": cal.crop_rows,
                "warnings": cal.warnings, "reason": cal.reason, "vendor": cal.vendor}  # fmt: skip

    @server.tool(annotations=read_only)
    def sem_plan(path: str, goal: str = "") -> dict:
        """Recognise what an SEM image shows (lines, holes, particles, layers, profile, tip,
        other) and draft its measurement (recipe, settings, region, processing), tried on the
        image. Status: ready, check (warnings) or needs_user (unclear image or no usable
        result). Changes nothing: apply it with sem_analyze(apply=True) once the user agrees."""
        from vexel.packs.sem.plan import memory_store, plan_file

        plan, cal, _ = plan_file(path, goal, memory=memory_store())
        fp = plan.fingerprint
        return {"kind": fp.kind if fp else None, "confidence": fp.confidence if fp else None, "recipe": plan.recipe, "status": plan.status,
                "settings": plan.params, "region": plan.region, "processing": [s["op"] for s in plan.steps], "reasons": plan.reasons,
                "trials": [{"change": a.change, "problems": a.problems, "warnings": a.warnings} for a in plan.attempts],
                "planner": plan.planner, "calibration": cal.describe()}  # fmt: skip

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    def sem_analyze(path: str, recipe: str | None = None, region: list[float] | None = None, settings: dict | None = None,
                    apply: bool = False, goal: str = "") -> dict:  # fmt: skip
        """Measure an SEM image. With `recipe` (lines, holes, particles, pores, fibres, layers, profile, tip;
        `region` [x0, y0, x1, y1] pixels; `settings` as in the recipe): that measurement. With
        apply=True and no recipe: the sem_plan plan, added to the image's record (only after the
        user agreed to it). Without either: the measurements already in the record. Values are in
        metres when calibrated, else pixels."""
        from vexel.packs.sem import calibrate as C
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.measure import scale_from
        from vexel.packs.sem.plan import memory_store, plan_file, remember

        cal = C.for_file(path)
        ms = measure_io.load_record(cal.sha256) or measure_io.new_set(path, cal)
        ms.scale = scale_from(cal, ms.scale.tilt)
        if recipe:
            ms.add_analysis(recipe, region, **(settings or {}))
            measure_io.autosave(ms)
        elif apply:
            plan, _, ms = plan_file(path, goal, memory=memory_store())
            if not plan.recipe or plan.status == "needs_user":
                return {"applied": False, "status": plan.status, "reasons": plan.reasons}
            plan.apply(ms)
            measure_io.autosave(ms)
            remember(memory_store(), plan, True, path)
        if not ms.analyses:
            return {"analyses": [], "note": "no automatic measurements: give a recipe, or apply a plan"}
        out = []
        for an in measure_io.analyses_of(ms, C.load_image(path)):
            out.append({"id": an.spec.id, "recipe": an.spec.recipe, "region": an.spec.region, "settings": an.spec.params, "error": an.error,
                        "values": [{"key": k, "label": label, "value": v, "kind": kind} for k, label, v, kind in an.summary],
                        "warnings": an.warnings, "objects": len(an.objects)})  # fmt: skip
        return {"calibration": cal.describe(), "unit": "m" if cal.ok else "px", "analyses": out}

    # -- Fluorescence, Industrial QC, Audit & Models (P2 M2.3) ----------------------------------

    @server.tool(annotations=read_only)
    def fluo_probe(path: str, series: int = 0, timepoint: int = 0) -> dict:
        """Inspect a fluorescence image (OME-TIFF, TIFF, CZI, ND2, LIF) without modifying it:
        shape, channels, pixel size, z-stack/timepoint metadata, scenes, and saturation QC."""
        from vexel.packs.fluo.io import bit_depth_unknown, likely_bit_depth
        from vexel.packs.fluo.io import read as fluo_read
        from vexel.packs.fluo.prep import channel_qc

        img = fluo_read(path, series=series, timepoint=timepoint)
        qc = channel_qc(img.channels, img.saturation)
        return {
            "path": str(path),
            "shape": list(img.shape),
            "n_channels": img.n_channels,
            "channels": img.names,
            "pixel_size_um": img.pixel_size,
            "z_planes": img.z_planes,
            "z_step_um": img.z_step,
            "n_timepoints": img.n_timepoints,
            "scenes": img.scenes,
            "saturation_level": img.saturation,
            "bit_depth_unknown": bit_depth_unknown(img),  # True: ask the user for the camera's bit depth
            "likely_bit_depth": likely_bit_depth(img) if bit_depth_unknown(img) else None,
            "channel_qc": [
                {"channel": img.names[q.channel], "saturated": q.saturated, "saturated_fraction": q.saturated_fraction}
                for q in qc
            ],
        }

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    def fluo_analyze(
        path: str,
        nuclear: int | None = None,
        cytoplasm: int | None = None,
        method: str = "classical",
        exclude_border: bool = True,
        out_dir: str | None = None,
        bit_depth: int | None = None,
    ) -> dict:
        """Run deterministic 2D fluorescence cell segmentation & intensity metrology. A z-stack is
        analysed as its maximum-intensity projection (3D analysis is only in the desktop window).
        ``bit_depth``: the camera's bit depth (e.g. 12) when the file does not record it, so
        saturated cells are flagged. Optionally writes ``cells.csv`` and ``summary.json`` into ``out_dir``."""
        from vexel.packs.fluo import analysis as fan
        from vexel.packs.fluo.io import read as fluo_read

        img = fluo_read(path, bit_depth=bit_depth)
        n_idx, c_idx, _ = fan.guess_roles(img)
        settings = fan.Settings(
            nuclear=n_idx if nuclear is None else int(nuclear),
            cytoplasm=c_idx if cytoplasm is None else int(cytoplasm),
            method=method,
            exclude_border=bool(exclude_border),
        )
        res = fan.run(img, settings)
        written: dict[str, str] = {}
        if out_dir is not None:
            out = Path(out_dir).resolve()
            if ".." in Path(out_dir).parts:
                raise ValueError("out_dir must not contain path traversal segments ('..')")
            out.mkdir(parents=True, exist_ok=True)
            csv_path = out / "cells.csv"
            res.cells.to_csv(csv_path, index=False)
            summary_path = out / "summary.json"
            summary_path.write_text(json.dumps(res.summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
            written = {"cells_csv": str(csv_path), "summary_json": str(summary_path)}
        return {
            "summary": res.summary,
            "n_cells": int(len(res.cells)),
            "method_used": res.segmentation.used,
            "qc": [{"channel": q.channel, "saturated": q.saturated, "saturated_fraction": q.saturated_fraction} for q in res.qc],
            "written": written,
        }

    @server.tool(annotations=read_only)
    def run_spc_check(
        values: list[float],
        metric: str = "metric",
        lsl: float | None = None,
        usl: float | None = None,
        target: float | None = None,
        subgroup_size: int = 1,
    ) -> dict:
        """Evaluate industrial SPC (I-MR or Xbar-R), Cp/Cpk/Pp/Ppk capability and all 8 Nelson rules."""
        from vexel.batch.spc import SpcSpec, analyse_spc

        rep = analyse_spc(values, SpcSpec(metric=metric, lsl=lsl, usl=usl, target=target, subgroup_size=subgroup_size))
        out = rep.to_dict()
        out["in_control"] = rep.in_control
        return out

    @server.tool(annotations=read_only)
    def run_msa_study(
        values: list[float],
        reference: float | None = None,
        tolerance: float | None = None,
    ) -> dict:
        """Run AIAG Type 1 MSA repeatability & bias study (Cg, Cgk, 3sigma, acceptability status)."""
        from vexel.engine.uncertainty import type1_msa

        return type1_msa(values, reference=reference, tolerance=tolerance).to_dict()

    @server.tool(annotations=read_only)
    def verify_audit_trail(path: str) -> dict:
        """Verify integrity of a hash-chained JSONL audit log (detects tampering or missing entries)."""
        from vexel.engine.audit import verify_audit_log

        return verify_audit_log(path).to_dict()

    @server.tool(annotations=read_only)
    def list_installed_models() -> dict:
        """List locally installed models with version, task, SHA-256 and commercial licence status."""
        from vexel.runtime.model_store import installed, prompt_models

        rows = []
        for card, folder in installed() + prompt_models():
            rows.append(
                {
                    "ref": card.ref,
                    "task": card.task,
                    "framework": card.framework,
                    "license": card.license,
                    "commercial_use": card.commercial_use,
                    "folder": str(folder),
                }
            )
        return {"models": rows}

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False))
    def export_model_pack(dest_zip: str, refs: list[str] | None = None, checkpoints: bool = False) -> dict:
        """Package redistributable installed models into an offline verified .zip model pack."""
        from vexel.runtime.model_pack import export_pack

        p = Path(dest_zip)
        if ".." in p.parts:
            raise ValueError("dest_zip must not contain path traversal segments ('..')")
        if p.suffix.lower() != ".zip":
            raise ValueError("dest_zip must end with .zip")
        sha, entries = export_pack(p, refs=refs, checkpoints=checkpoints)
        return {
            "dest": str(p),
            "sha256": sha,
            "entries": [{"ref": e.ref, "included": e.included, "reason": e.reason} for e in entries],
        }

    return server


def main() -> int:
    build_server().run("stdio")
    return 0
