"""Route 1 unified desktop shell: hosts the single React Web UI inside a native desktop window
(PySide6 QWebEngineView when available, or local browser fallback) backed by the local Python
FastAPI compute engine on 127.0.0.1.

Usage:
    vexel desktop                       # serves built dist/ + opens native desktop window
    vexel desktop --dev-url http://127.0.0.1:3000   # attaches desktop shell to Vite dev server
    vexel desktop --ui-dir ../dist --port 8765
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlencode


def _pick_free_port(preferred: int = 0) -> int:
    if preferred and preferred > 0:
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url.rstrip('/')}/api/v1/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:  # noqa: S310 - strictly 127.0.0.1
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)
    return False


def start_local_engine(
    *,
    port: int = 0,
    ui_dir: Path | str | None = None,
) -> tuple[Any, threading.Thread, str]:
    """Start the local FastAPI engine bound strictly to 127.0.0.1 in a background thread."""
    import uvicorn  # type: ignore[import-not-found]

    from vexel.server.api import create_app

    chosen_port = _pick_free_port(port)
    app = create_app(ui_dir=ui_dir)
    config = uvicorn.Config(app, host="127.0.0.1", port=chosen_port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="vexel-local-engine", daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{chosen_port}"
    if not _wait_for_health(base_url):
        server.should_exit = True
        raise RuntimeError(f"Vexel local Python engine failed to start on {base_url}")
    return server, thread, base_url


def _launch_qt_webview(target_url: str, title: str = "Vexel") -> bool:
    """Open target_url inside a native QtWebEngineView window; returns False if unavailable."""
    try:
        from qtpy.QtCore import QUrl  # type: ignore[import-not-found]
        from qtpy.QtWebEngineWidgets import QWebEngineView  # type: ignore[import-not-found]
        from qtpy.QtWidgets import QApplication, QMainWindow  # type: ignore[import-not-found]
    except Exception:
        return False

    qt_app = QApplication.instance() or QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle(title)
    win.resize(1440, 920)
    view = QWebEngineView(win)
    view.setUrl(QUrl(target_url))
    win.setCentralWidget(view)
    win.show()
    qt_app.exec()
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vexel desktop",
        description="Launch Vexel's unified Web UI backed by the local Python scientific engine.",
    )
    parser.add_argument("--port", type=int, default=0, help="local engine port on 127.0.0.1 (default: auto)")
    parser.add_argument("--ui-dir", default=None, help="path to built React dist/ directory")
    parser.add_argument(
        "--dev-url",
        default=None,
        help="connect desktop shell to a running Vite dev server (e.g. http://127.0.0.1:3000)",
    )
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser if QtWebEngine is unavailable")
    args = parser.parse_args(argv)

    try:
        server, thread, engine_url = start_local_engine(port=args.port, ui_dir=args.ui_dir)
    except ImportError:
        print("the desktop shell needs the 'web' extra: uv sync --extra web (or pip install 'vexel[web]')", file=sys.stderr)
        return 2

    query = urlencode({"engine": "python", "desktop": "1", "pythonUrl": engine_url})
    if args.dev_url:
        base = args.dev_url.rstrip("/")
        if not base.startswith(("http://127.0.0.1", "http://localhost")):
            server.should_exit = True
            print("--dev-url must point to localhost or 127.0.0.1", file=sys.stderr)
            return 2
        target_url = f"{base}/?{query}"
    else:
        target_url = f"{engine_url}/?{query}"

    print(f"Vexel unified engine listening on {engine_url}")
    print(f"Opening unified UI: {target_url}")

    try:
        launched_qt = _launch_qt_webview(target_url)
        if not launched_qt:
            if not args.no_browser:
                webbrowser.open(target_url)
            print("QtWebEngineWidgets not installed; running in local browser mode. Press Ctrl+C to stop.")
            while thread.is_alive():
                time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
    return 0


__all__ = ["main", "start_local_engine"]
