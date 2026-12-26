from __future__ import annotations

from pathlib import Path

import pytest

from vexel.synthetic.droplets import DropletSynthConfig, write_dataset

_QT_APP: list = []  # the first QApplication any test makes, kept until the run ends
_GUI_FILES: dict[str, bool] = {}
# Files whose tests take longest without windows (about 3 minutes together on a laptop, three
# times that on CI): marked ``slow`` so CI runs them in a job of their own, beside the fast one.
SLOW_FILES = {"test_stream.py", "test_agent.py", "test_corrections.py", "test_review_and_report.py"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests in files that use Qt or the windows are marked ``gui``: CI runs the rest first, as a
    fast job (``-m "not gui"``), and the GUI tests in a job of their own."""
    for item in items:
        path = str(item.fspath)
        if path not in _GUI_FILES:
            text = Path(path).read_text(encoding="utf-8")
            _GUI_FILES[path] = "qtpy" in text or "vexel.ui" in text or "PySide6" in text
        if _GUI_FILES[path]:
            item.add_marker(pytest.mark.gui)
        if Path(path).name in SLOW_FILES:
            item.add_marker(pytest.mark.slow)


def pytest_configure(config: pytest.Config) -> None:
    """Qt ends the process on a fatal error; on Windows that skips Python's crash report, and
    pytest holds back what was printed. So fatal messages go to the real stderr."""
    import os
    import sys

    try:
        from qtpy.QtCore import QtMsgType, qInstallMessageHandler
    except ImportError:
        return
    capture = config.pluginmanager.getplugin("capturemanager")
    if capture is None:
        return
    with capture.global_and_fixture_disabled():
        fd = os.dup(2)

    def show(kind, _context, message) -> None:
        if kind == QtMsgType.QtFatalMsg:
            os.write(fd, f"\nQt fatal: {message} [{os.environ.get('PYTEST_CURRENT_TEST')}]\n".encode())
        else:
            print(message, file=sys.stderr)

    qInstallMessageHandler(show)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item):
    """As in the application (``vexel.ui.shared.garbage``): once windows exist, Python's garbage is
    collected on this thread only, here after each test."""
    import gc
    import sys

    if "qtpy.QtWidgets" not in sys.modules:
        return (yield)
    gc.disable()
    try:
        return (yield)
    finally:
        gc.collect()


def pytest_runtest_teardown(item: pytest.Item) -> None:
    """Keep the QApplication alive for the whole run. The GUI test files hold it in module
    fixtures; freed when a module ends while windows from earlier tests still exist, Qt aborts the
    process (seen on macOS and Linux CI). Qt is not imported here for tests that never used it."""
    import sys

    if not _QT_APP and "qtpy.QtWidgets" in sys.modules:
        app = sys.modules["qtpy.QtWidgets"].QApplication.instance()
        if app is not None:
            _QT_APP.append(app)


@pytest.fixture(scope="session")
def droplet_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Small synthetic droplet video with truth: ``<dir>/droplets.ome.tif`` and ``<dir>/truth``."""
    root = tmp_path_factory.mktemp("droplets")
    write_dataset(root, DropletSynthConfig(n_frames=200, seed=11))
    return root


@pytest.fixture(scope="session")
def cells_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic droplets carrying Poisson-distributed cells; truth has ``n_cells``."""
    root = tmp_path_factory.mktemp("cells")
    write_dataset(root, DropletSynthConfig(n_frames=200, seed=5, cell_lambda=1.2))
    return root


@pytest.fixture(scope="session")
def fluo_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two-channel (brightfield, fluorescence) digital-assay video; truth has ``positive``."""
    root = tmp_path_factory.mktemp("fluo")
    write_dataset(root, DropletSynthConfig(n_frames=300, seed=1, fluorescence=True, fluo_lambda=0.7))
    return root


@pytest.fixture(scope="session")
def hard_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run with flagged droplets: faint cells in noisy video (unstable counts)."""
    from vexel.engine import Recipe, run_recipe
    from vexel.readers import open_volume

    root = tmp_path_factory.mktemp("hard")
    video = write_dataset(root, DropletSynthConfig(n_frames=300, seed=26, cell_lambda=1.0, cell_contrast=15.0, noise_sigma=6.0))
    run_recipe(Recipe.load("droplet_encapsulation"), open_volume(video), root / "run", hash_input=False)
    return root / "run"


@pytest.fixture(autouse=True)
def _own_trainset(monkeypatch, tmp_path_factory):
    """Each test has its own training set (``vexel.train.trainset``), never the one in ~/.vexel."""
    monkeypatch.setenv("VEXEL_TRAINSET", str(tmp_path_factory.mktemp("trainset")))


@pytest.fixture(autouse=True)
def _no_leftover_windows():
    """Windows a test leaves open are deleted when it ends. Left alive, every later theme switch
    re-styles all of them (``theme.apply_live``): the appearance test took 2 s alone and 22.6 s in
    the full run. They are closed first (their closeEvent stops threads and timers; none of them
    asks a question), and what that queued runs before they are deleted."""
    import sys

    def app():
        qtw = sys.modules.get("qtpy.QtWidgets")
        return qtw.QApplication.instance() if qtw is not None else None

    a = app()
    before = set(map(id, a.topLevelWidgets())) if a is not None else set()
    yield
    a = app()
    if a is None:
        return
    from qtpy.QtCore import QCoreApplication, QEvent

    left = [w for w in a.topLevelWidgets() if id(w) not in before]
    for w in left:
        w.close()
    if left:
        QCoreApplication.processEvents()
    for w in left:
        w.deleteLater()
    if left:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(autouse=True)
def _no_escaped_errors(monkeypatch):
    """An exception raised in a Qt signal handler is only printed (PySide calls sys.excepthook):
    it would pass unnoticed. Any such error during a test fails the test (0.8 phase 2)."""
    import sys
    import traceback

    escaped: list[str] = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: escaped.append("".join(traceback.format_exception(t, e, tb))))
    yield
    try:  # what is still queued (deferred deletions, single-shot timers) belongs to this test too
        from qtpy.QtCore import QCoreApplication

        if QCoreApplication.instance() is not None:
            QCoreApplication.processEvents()
    except ImportError:
        pass
    if escaped:
        pytest.fail("an error escaped to sys.excepthook (a signal handler raised):\n" + escaped[0][-3000:], pytrace=False)


@pytest.fixture(autouse=True)
def _sem_window_answers_yes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The SEM window's yes/no questions (switching workflow removes the old one's results) are
    answered "yes" in tests instead of opening a modal dialog nobody can click; each question is
    recorded in the returned list."""
    asked: list[tuple[str, str]] = []
    try:
        from vexel.ui import sem_window
    except Exception:  # noqa: BLE001 - no Qt in this environment
        return asked
    monkeypatch.setattr(sem_window.SemWindow, "_ask", lambda self, title, text: asked.append((title, text)) or True)
    return asked


@pytest.fixture(autouse=True)
def _earlier_runs_start_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reopening data that has a saved run asks 加载上次结果 / 从零开始 (every module since UI4, as
    the droplet runs are saved beside the recording). Tests answer 从零开始 instead of opening a
    modal dialog nobody can click; tests about the question replace it on their window."""
    try:
        from vexel.ui.shell.window import ShellMixin
    except Exception:  # noqa: BLE001 - no Qt in this environment
        return
    monkeypatch.setattr(ShellMixin, "_ask_load_earlier", lambda self, text: False)


@pytest.fixture(autouse=True)
def _preview_switch_restored():
    """``vexel gui --preview`` sets VEXEL_PREVIEW in the process environment; a test that runs it
    must not leave preview features on for the tests after it (the 液滴 帮助 menu gains
    规划模型设置…)."""
    import os

    before = os.environ.get("VEXEL_PREVIEW")
    yield
    if before is None:
        os.environ.pop("VEXEL_PREVIEW", None)
    else:
        os.environ["VEXEL_PREVIEW"] = before


@pytest.fixture(autouse=True)
def _recent_files_apart(tmp_path, monkeypatch):
    """文件 → 最近打开 writes to the test's folder, never to the person's ~/.vexel."""
    from vexel.ui.shell import recent

    monkeypatch.setattr(recent, "recent_path", lambda: tmp_path / "recent.json")
