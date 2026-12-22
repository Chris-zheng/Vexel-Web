"""What the fluorescence window knows about the open image and its analysis, in one object
(docs/review_modularity.md, M3).

The window and its parts (channels, z-stack, workflow, outline editing) used to keep this state
as loose attributes of the window that any part could set. ``FluoSession`` holds it instead; the
window's old attribute names (``img``, ``result``, ``_stale`` ...) still work and read and write
the session, so parts move to the session one at a time. Nothing here needs Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vexel.core.command_stack import CommandStack
from vexel.ui.shared.session import bind_session


@dataclass
class FluoSession:
    path: str | None = None  # the image file (None: an array, e.g. from a script)
    img: Any = None  # vexel.packs.fluo.io.FluoImage
    workflow: str | None = None  # key of packs.fluo.analysis.WORKFLOWS
    settings: Any = None  # packs.fluo.analysis.Settings, as the panels show them
    method_chosen: bool = False  # the person picked the segmentation method (do not reset it)
    changes: list[Any] = field(default_factory=list)  # adaptations to the image (shown before running)
    result: Any = None  # packs.fluo.analysis.Result
    stale: bool = False  # the settings changed since the result was made
    result_serial: int = 0  # counts results, so cached drawings of an old one are not reused
    ranges: list[tuple[float, float]] = field(default_factory=list)  # display range per channel
    spot_choice: str | None = None  # channels the person chose for this workflow (None: guessed)
    coloc_choice: tuple[str, str] | None = None
    viability_choice: tuple[str, str] | None = None  # (live stain, dead stain)
    undo: CommandStack = field(default_factory=lambda: CommandStack(max_depth=50))  # applied changes to the result
    editor: Any = None  # packs.fluo.edit.OutlineEditor while 修改轮廓 is on (None: not editing)
    mixing_source: str = ""  # where the crosstalk matrix came from (single-stain controls, typed in)
    file_saturation: float | None = None  # fraction of saturated pixels in the file as read
    # what is on screen (view state, not analysis): the channels shown, z-stack planes and 3D
    shown: Any = None  # np.ndarray, the channels in the picture now (for the readout)
    planes_cache: dict[str, Any] = field(default_factory=dict)  # z-stack projections and planes already made
    volume: Any = None  # the z-stack prepared for turning in 3D (made when first shown)
    cross: tuple[int, int] = (0, 0)  # orthogonal views: the row and column they cross at
    labels_in_3d: int = 0  # result_serial of the result whose objects the 3D view shows (0: none)
    # the steps (UI1): ⑤ 报告 is done once something was exported; steps the person skipped
    reported: bool = False
    skipped: set[str] = field(default_factory=set)

    def new_image(self, img: Any, path: str | None) -> None:
        """A new image: its result, choices and undo history no longer apply."""
        self.img, self.path = img, path
        self.result, self.stale, self.changes = None, False, []
        self.undo.clear()
        self.editor, self.file_saturation, self.shown, self.volume, self.labels_in_3d = None, None, None, None, 0
        self.planes_cache = {}
        self.reported, self.skipped = False, set()

    def new_result(self, result: Any) -> None:
        self.result = result
        self.result_serial += 1
        self.stale = False


# the window attributes that are the session's (window name -> session field)
WINDOW_FIELDS = {
    "path": "path", "img": "img", "workflow": "workflow", "settings": "settings", "_method_chosen": "method_chosen",
    "changes": "changes", "result": "result", "_stale": "stale", "_result_serial": "result_serial", "ranges": "ranges",
    "spot_choice": "spot_choice", "coloc_choice": "coloc_choice", "viability_choice": "viability_choice", "_cmd_stack": "undo",
    "_edit": "editor", "_mixing_source": "mixing_source", "_file_saturation": "file_saturation", "_shown": "shown",
    "_planes_cache": "planes_cache", "_volume": "volume", "_cross": "cross", "_labels_in_3d": "labels_in_3d",
    "_reported": "reported", "_skipped": "skipped",
}  # fmt: skip


session_properties = bind_session(WINDOW_FIELDS)  # the fluorescence window's names -> its FluoSession


__all__ = ["FluoSession", "WINDOW_FIELDS", "session_properties"]
