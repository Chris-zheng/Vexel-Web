"""HTTP API of the Vexel engine (``vexel serve``, optional extra ``web``): operators,
recipes, models and recipe runs under ``/api/v1/*``, for the web workbench and scripts.

It reads files from this computer, so it is local by default: it listens on 127.0.0.1,
browsers may call it only from pages served by localhost, and with ``VEXEL_SERVE_ROOT``
set only files inside that folder can be run.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vexel.engine import Recipe, run_recipe
from vexel.modules import modules as list_modules
from vexel.ops import list_ops
from vexel.packs import builtin_recipes
from vexel.plugins import file_status, load_plugins, model_cards
from vexel.readers import list_readers, open_volume


class RunRequest(BaseModel):
    """A recipe run (module level: FastAPI must be able to resolve it as the request body)."""

    path: str
    recipe: str | dict[str, Any]
    settings: dict[str, Any] = Field(default_factory=dict)
    pixel_size: float | None = None
    space_unit: str | None = None
    frame_interval: float | None = None
    max_frames: int | None = None
    in_memory: bool | None = True
    table_limit: int = Field(5000, ge=1, le=50000)
    table_offset: int = Field(0, ge=0)
    skip_input_hash: bool = False


def create_app() -> Any:
    """Create the FastAPI application (optional dependency: ``fastapi`` + ``uvicorn``)."""
    import hmac

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse

    from vexel import __version__

    app = FastAPI(title="Vexel Engine API", version=__version__)

    api_token = os.environ.get("VEXEL_API_TOKEN", "").strip()
    raw_origins = os.environ.get("VEXEL_CORS_ORIGINS", "").strip()
    extra_origins = [
        o.strip().rstrip("/")
        for o in raw_origins.split(",")
        if o.strip() and o.strip() != "*" and (o.strip().startswith("http://") or o.strip().startswith("https://"))
    ]

    # Localhost by default; explicit VEXEL_CORS_ORIGINS may be configured for remote GPU testing (never wildcard '*')
    app.add_middleware(
        CORSMiddleware,
        allow_origins=extra_origins,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Requested-With"],
        expose_headers=["X-Vexel-Sha256"],
    )

    if api_token:
        @app.middleware("http")
        async def _verify_remote_bearer(request: Request, call_next: Any) -> Any:
            if request.method == "OPTIONS" or not request.url.path.startswith("/api/v1/") or request.url.path == "/api/v1/health":
                return await call_next(request)
            auth = request.headers.get("authorization", "")
            provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not provided or not hmac.compare_digest(provided, api_token):
                return JSONResponse(status_code=401, content={"detail": "Missing or invalid Bearer token."})
            return await call_next(request)

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "vexel-python",
            "version": __version__,
            "auth_required": bool(api_token),
            "capabilities": [
                "sem",
                "sem_calibrate",
                "sem_encapsulin",
                "fluo",
                "dl_roi_train",
                "dl_sse",
                "dl_onnx_infer",
                "dl_sam_prompt",
            ],
            "readers": list_readers(),
            "modules": [{"id": m.id, "name": m.name, "name_en": m.name_en, "status": m.status} for m in list_modules()],
        }

    @app.get("/api/v1/contracts/ui")
    def ui_contracts() -> dict[str, Any]:
        import json

        from vexel.ui.visual_tokens import TOKENS

        recipes_contract: dict[str, Any] = {}
        here = Path(__file__).resolve()
        for parent in here.parents:
            cand = parent / "shared" / "ui_contract" / "recipes_schema.json"
            if cand.is_file():
                try:
                    recipes_contract = json.loads(cand.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                break
        return {"visual_tokens": TOKENS, "recipes_schema": recipes_contract}

    @app.get("/api/v1/operators")
    def operators() -> dict[str, Any]:
        return {"operators": [op.describe() for op in list_ops()]}

    @app.get("/api/v1/recipes")
    def recipes() -> dict[str, Any]:
        items = []
        for name, raw in builtin_recipes().items():
            rec = Recipe.from_json(raw).resolve()
            items.append({"name": name, "description": rec.description, "steps": [s.model_dump(mode="json") for s in rec.steps]})
        return {"recipes": items}

    @app.get("/api/v1/models")
    def models() -> dict[str, Any]:
        plugins = load_plugins()
        cards = [c.to_json() | {"file_status": file_status(c)} for c in model_cards()]
        return {"models": cards, "plugins": [p.__dict__ for p in plugins]}

    @app.post("/api/v1/run")
    def run(req: RunRequest) -> dict[str, Any]:
        root = os.environ.get("VEXEL_SERVE_ROOT", "").strip()
        target = Path(req.path).expanduser().resolve()
        if root and not target.is_relative_to(Path(root).expanduser().resolve()):
            raise HTTPException(status_code=403, detail="path is outside VEXEL_SERVE_ROOT")
        if not target.exists():
            raise HTTPException(status_code=404, detail="no such file")
        try:
            rec = Recipe.model_validate(req.recipe) if isinstance(req.recipe, dict) else Recipe.load(req.recipe)
            if req.settings:
                rec = rec.with_overrides(req.settings)
            vol = open_volume(str(target), pixel_size=req.pixel_size, space_unit=req.space_unit, frame_interval=req.frame_interval)
            with tempfile.TemporaryDirectory(prefix="vexel-api-run-") as tmp_dir:
                out_dir = Path(tmp_dir) / "run"
                result = run_recipe(
                    rec,
                    vol,
                    out_dir,
                    max_frames=req.max_frames,
                    hash_input=not req.skip_input_hash,
                    report=False,
                    in_memory=req.in_memory,
                )
                tables: dict[str, list[dict[str, Any]]] = {}
                table_meta: dict[str, dict[str, Any]] = {}
                for k, df in result.tables.items():
                    total = int(len(df))
                    sliced = df.iloc[req.table_offset : req.table_offset + req.table_limit]
                    returned = int(len(sliced))
                    tables[k] = sliced.to_dict(orient="records")
                    table_meta[k] = {
                        "total_rows": total,
                        "offset": req.table_offset,
                        "returned_rows": returned,
                        "truncated": (req.table_offset + returned) < total,
                    }
                return {
                    "status": result.status,
                    "result_digest": result.result_digest,
                    "summary": result.summary,
                    "provenance": result.provenance,
                    "tables": tables,
                    "table_meta": table_meta,
                    "warnings": [v.message() for v in result.violations],
                }
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}") from e

    from vexel.server.dl_api import register as register_dl
    from vexel.server.fluo_api import register as register_fluo
    from vexel.server.sem_api import register as register_sem

    register_sem(app)
    register_dl(app)
    register_fluo(app)

    # P1 Dual-End Sync: serve the unified React/Vite build (../dist) directly on the local Python server
    ui_dist = _resolve_ui_dist()
    if ui_dist is not None:
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=str(ui_dist), html=True), name="vexel-ui")
    else:
        from fastapi.responses import HTMLResponse

        @app.get("/", response_class=HTMLResponse)
        def missing_ui_notice() -> str:
            return (
                "<!doctype html><html><body style='font-family:system-ui;padding:2rem;background:#0b0e17;color:#e2e8f0'>"
                "<h2>Vexel Unified UI bundle (<code>dist/</code>) not found</h2>"
                "<p>Run <code>npm run build</code> in the repository root (or <code>vexel/scripts/build_dist.sh</code>) "
                "to build the unified Web/Desktop UI, then reload this page.</p>"
                "<p>API health: <a style='color:#38bdf8' href='/api/v1/health'>/api/v1/health</a></p>"
                "</body></html>"
            )

    return app


def _resolve_ui_dist() -> Path | None:
    """Locate the unified React/Vite `dist/` directory for dual-end Web & Desktop UI parity."""
    env_dir = os.environ.get("VEXEL_UI_DIST", "").strip()
    candidates: list[Path] = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    here = Path(__file__).resolve()
    # Repo layout: <repo>/vexel/src/vexel/server/api.py -> <repo>/dist
    for parent in here.parents:
        cand = parent / "dist"
        if (cand / "index.html").is_file():
            return cand
        candidates.append(cand)
    for c in candidates:
        if (c / "index.html").is_file():
            return c
    return None


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn  # type: ignore[import-not-found]

    uvicorn.run(create_app(), host=host, port=port)
