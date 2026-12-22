"""SEM particle correction, classes, ROI training, and ground-truth outline controller (M1.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.info import with_info
from vexel.ui.sem_canvas import TOOL_HINTS
from vexel.ui.widgets import muted
from vexel.ui.workflow import TAB_3D, TAB_AUTO, TAB_MEASURE, TAB_PROCESSING


class SemTrainMixin:
    """Particle corrections, classes, ROI training and ground-truth outlines for SemWindow."""

    # -- correcting an automatic particle measurement ------------------------------------------

    def _shown_analysis(self) -> Any:
        row = self.auto_list.currentRow() if hasattr(self, "auto_list") else -1
        if self.ms is None or not 0 <= row < len(self.ms.analyses):
            return None
        return self.ms.analyses[row]

    @staticmethod
    def _edit_point(edit: dict[str, Any]) -> tuple[float, float] | None:
        """Where an edit is, in image pixels: its point, or the middle of its outline or line."""
        for key in ("polygon", "line", "points"):
            pts = edit.get(key)
            if pts:
                a = np.asarray(pts, float)
                return float(a[:, 0].mean()), float(a[:, 1].mean())
        at = edit.get("at")
        return (float(at[0]), float(at[1])) if at else None

    def _training_region_at(self, edit: dict[str, Any]) -> Any:
        """The training region an edit made on 标注与训练 belongs to: the one it is in (the selected
        one first), whatever is selected in the list. Clicking a particle inside region 1 while the
        automatic result or region 2 was selected used to add it there, where it did not show."""
        p = self._edit_point(edit)
        if p is None:
            return self._selected_roi()
        x, y = p
        inside = [a for a in self._rois() if a.region and a.region[0] <= x <= a.region[2] and a.region[1] <= y <= a.region[3]]
        sel = self._selected_roi()
        return sel if sel in inside else (inside[-1] if inside else None)

    def add_particle_edit(self, edit: dict[str, Any]) -> Any:
        """Add a correction to the selected particle measurement and recompute it. On 标注与训练 it
        goes to the training region it is in, and an edit outside every region is refused."""
        from vexel.packs.sem.corrections import ParticleEdit

        spec = self._shown_analysis()
        if getattr(self, "seg_page_name", "") == "train" and self._rois():
            spec = self._training_region_at(edit)
            if spec is None:
                self.say(tr("这里不在任何训练区域里：在区域里面点选，或先框选一个训练区域"))
                return None
        if spec is None or spec.recipe != "particles":
            self.say(tr("先在“自动测量”里选中一次颗粒测量"))
            return None
        try:
            ParticleEdit.model_validate(edit)
        except ValueError as e:
            self.say(tr(f"无法修正：{e}"))
            return None
        if edit.get("kind") == "add" and "cls" not in edit and len(self._class_names()) >= 2:
            edit = {**edit, "cls": self.current_class()}  # an added particle has the chosen class
        self._push_undo(label=f"particle_edit:{edit.get('kind', '')}")
        clean_edit = {k: v for k, v in edit.items() if v is not None}
        n_before = len(spec.edits)
        spec.edits.append(clean_edit)
        self._audit(
            "manual_edit_particle",
            reason=str(clean_edit.get("kind", "")),
            before={"analysis_id": spec.id, "n_edits": n_before},
            after={"analysis_id": spec.id, "n_edits": len(spec.edits), "edit_kind": clean_edit.get("kind")},
            extra={"edit": clean_edit},
        )
        self._auto_select = spec.id
        self._changed()
        return spec

    # -- training a model from corrected particles --------------------------------------------

    _train_hint = False
    _train_thread: QThread | None = None
    _train_job: Any = None

    def _build_my_model_card(self, v: QVBoxLayout) -> None:
        """我的模型: the particle model trained here, how it compares with the classical method on
        held-back regions, and the two ways on: segment with it, or train (again)."""
        self.my_model_card = QFrame()
        self.my_model_card.setObjectName("card")
        cl = QVBoxLayout(self.my_model_card)
        cl.setContentsMargins(10, 8, 10, 10)
        cl.setSpacing(6)
        title, _b = with_info(QLabel(tr("我的模型")), "用你圈出的颗粒训练的颗粒模型，在这台电脑上训练，图像不离开本机。\n"
                                                     "训练：框选 2–3 个不同的区域，把每个区域里的颗粒全部圈出来（先由当前方法预填，再用点选添加、画笔等修正），再点“开始训练”。"
                                                     "每次训练会留出一部分区域不参与训练，用来比较新模型和经典方法；新模型更好才会启用。")  # fmt: skip
        title.findChild(QLabel).setStyleSheet("font-weight: 650;")
        cl.addWidget(title)
        self.my_model_info = muted("")
        self.my_model_info.setWordWrap(True)
        cl.addWidget(self.my_model_info)
        row = QHBoxLayout()
        self.my_model_btn = QPushButton(tr("用我的模型分割"))
        self.my_model_btn.clicked.connect(lambda: self.run_model_particles())
        self.train_start_btn = QPushButton(tr("用颗粒训练模型…"))
        self.train_start_btn.clicked.connect(lambda: self.start_roi_annotation())
        from qtpy.QtWidgets import QToolButton

        self.my_model_more = QToolButton()
        self.my_model_more.setText("…")
        self.my_model_more.setToolTip(tr("模型履历、停用"))
        self.my_model_more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        mm = QMenu(self.my_model_more)
        mm.addAction(tr("模型履历…"), lambda: self.show_model_lineage())
        self.disable_model_action = mm.addAction(tr("停用这个模型，回到上一版"), lambda: self.disable_my_model())
        self.my_model_more.setMenu(mm)
        row.addWidget(self.my_model_btn)
        row.addWidget(self.train_start_btn)
        row.addWidget(self.my_model_more)
        cl.addLayout(row)
        self.model_run_btn = self.my_model_btn  # the old name (the AI side's 用模型找颗粒)
        v.addWidget(self.my_model_card)

    def _update_my_model_card(self) -> None:
        if not hasattr(self, "my_model_card"):
            return
        from vexel.ui.train_panel import history

        ref = self._particle_model()
        mine = next((e for e in reversed(history()) if e["ref"] == ref), None) if ref else None
        if ref is None:
            self.my_model_info.setText(tr("还没有模型：框选 2–3 个区域、圈出区域内全部颗粒后训练"))
        elif mine and mine.get("test"):
            t = mine["test"]
            self.my_model_info.setText(tr(f"{ref.split('@')[-1]}：留出区域上 F1 {t['model']['f1']:.2f}（经典方法 {t['classical']['f1']:.2f}），"
                                          f"直径误差 {t['model']['diameter_error']:.1%}"))  # fmt: skip
        else:
            self.my_model_info.setText(tr(f"导入的模型 {ref.split('@')[-1]}"))
            self.my_model_info.setToolTip(ref)
        ready = self.ms is not None and self.image is not None
        self.my_model_more.setEnabled(ref is not None)
        self.disable_model_action.setEnabled(bool(mine))
        self.my_model_btn.setEnabled(ready and ref is not None)
        self.my_model_btn.setObjectName("primary" if ref is not None else "")
        self.train_start_btn.setObjectName("" if ref is not None else "primary")
        for b in (self.my_model_btn, self.train_start_btn):
            b.style().unpolish(b)
            b.style().polish(b)
        self.train_start_btn.setEnabled(ready)
        self.train_start_btn.setVisible(not (hasattr(self, "train_section") and self.train_section.isVisibleTo(self) and self.train_section.is_open()))
        self.train_start_btn.setText(tr("再训练…") if ref is not None and self._has_training_data() else tr("用颗粒训练模型…"))

    ANNOTATE_TOOLS = [("fix_outline", "SAM 点选"), ("fix_brush", "画笔"), ("fix_background", "背景"), ("fix_brush_erase", "擦除"), ("fix_delete", "删除")]
    ANNOTATE_MORE = [("fix_draw", "画轮廓添加"), ("fix_merge", "合并"), ("fix_split", "切开"), ("fix_erase", "圈出擦除")]
    MIN_TRAIN_ROIS = 3

    def _build_train_section(self, v: QVBoxLayout) -> None:
        """标注与训练: ① training regions (at least three) → ② every particle in each region outlined
        with SAM clicks or the brush → ③ trained on this computer or the online GPU."""
        from qtpy.QtWidgets import QButtonGroup, QProgressBar, QToolButton

        from vexel.ui.section import Section

        back = QPushButton(tr("‹ 返回分割"))
        back.setFlat(True)
        back.setObjectName("link")
        back.clicked.connect(lambda: self.set_seg_page("segment"))
        v.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)
        self.train_section = Section("train", "训练模型", default_open=True)
        self.train_section.set_open(True)
        self.train_section.head.hide()  # the page is the section: no folding
        ts = self.train_section
        # ① regions
        ts.addWidget(self._step_head("①", "训练区域", "在图上点两个对角框出一个区域（约 10–30 个颗粒）。至少框 3 个不同的区域：密的、疏的、对比不同的。"
                                                   "有三个以上时留出其中一个不参与训练，用来比较新模型和经典方法。"))  # fmt: skip
        rrow = QHBoxLayout()
        self.roi_add_btn = QPushButton(tr("+ 框选区域"))
        self.roi_add_btn.clicked.connect(lambda: self.start_roi_annotation())
        self.roi_count = muted("")
        self.roi_delete_btn = QPushButton(tr("删除所选区域"))
        self.roi_delete_btn.setToolTip(tr("删除选中的训练区域和区域里标注的颗粒（可撤销，Delete 键）"))
        self.roi_delete_btn.clicked.connect(lambda: self.delete_training_roi())
        self.roi_suggest_btn = QPushButton(tr("建议标哪里"))
        self.roi_suggest_btn.setToolTip(tr("在图上用虚线框标出最值得标注的地方：模型与经典方法分歧大、或模型拿不准的区域。再点“加为训练区域”把分歧最大的一个加进来"))
        self.roi_suggest_btn.clicked.connect(lambda: self.suggest_regions())
        rrow.addWidget(self.roi_add_btn)
        rrow.addWidget(self.roi_suggest_btn)
        rrow.addWidget(self.roi_delete_btn)
        rrow.addWidget(self.roi_count, 1)
        ts.addLayout(rrow)
        self.roi_suggest_add_btn = QPushButton(tr("加为训练区域"))
        self.roi_suggest_add_btn.setToolTip(tr("把分歧最大的建议框加为训练区域"))
        self.roi_suggest_add_btn.clicked.connect(lambda: self.add_suggested_region(0))
        self.roi_suggest_add_btn.hide()
        ts.addWidget(self.roi_suggest_add_btn)
        self.roi_list = QListWidget()
        self.roi_list.currentRowChanged.connect(self._roi_selected)
        ts.addWidget(self.roi_list)
        from qtpy.QtGui import QShortcut

        for key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            sc = QShortcut(QKeySequence(key), self.roi_list)
            sc.setContext(Qt.ShortcutContext.WidgetShortcut)
            sc.activated.connect(lambda: self.delete_training_roi())
        # ② outlining the particles of the selected region
        ts.addWidget(self._step_head("②", "标注颗粒", "选中一个区域，标出里面的颗粒：先选类别，再 SAM 点选（点一下颗粒）、画笔涂出漏掉的，擦除或删除多余的。"
                                                   "标完的区域（点“本区域已标完”）里没标的都当作背景。没标完的区域也能用：用“背景”画笔涂出确定是背景的地方，"
                                                   "没涂也没标的部分不参与训练。“改类别”点一下颗粒，把它改成当前类别。“检查漏圈”用其他方法找可能漏掉的颗粒。"))  # fmt: skip
        krow = QHBoxLayout()
        krow.addWidget(QLabel(tr("类别")))
        self.class_pick = QComboBox()
        self.class_pick.setToolTip(tr("新标出的颗粒属于这个类别；背景总是有的（类别 0）。数字键 1–9 也可以切换"))
        self.class_pick.currentIndexChanged.connect(lambda *_: self._class_chosen())
        self.class_pick.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.class_pick.setMinimumContentsLength(6)
        krow.addWidget(self.class_pick, 1)
        cb = QPushButton(tr("改类别"))
        cb.setCheckable(True)
        cb.setToolTip(TOOL_HINTS["fix_classify"])
        cb.toggled.connect(lambda on: self._fix_toggled("fix_classify", on))
        krow.addWidget(cb)
        kmore = QToolButton()
        kmore.setText("…")
        kmore.setToolTip(tr("管理类别"))
        kmore.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        kmenu = QMenu(kmore)
        kmenu.addAction(tr("添加类别…"), lambda: self.add_class())
        kmenu.addAction(tr("重命名当前类别…"), lambda: self.rename_class())
        kmenu.addAction(tr("删除当前类别…"), lambda: self.remove_class())
        kmore.setMenu(kmenu)
        krow.addWidget(kmore)
        ts.addLayout(krow)
        for n in range(1, 10):
            ksc = QShortcut(QKeySequence(str(n)), self.train_page)
            ksc.setContext(Qt.ShortcutContext.WindowShortcut)
            ksc.activated.connect(lambda k=n: self._class_key(k))

        grid = QGridLayout()
        grid.setSpacing(4)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        self.annot_buttons: dict[str, QPushButton] = {}
        for i, (tool, label) in enumerate(self.ANNOTATE_TOOLS):
            b = QPushButton(tr(label))
            b.setCheckable(True)
            b.setToolTip(TOOL_HINTS[tool])
            b.toggled.connect(lambda on, t=tool: self._fix_toggled(t, on))
            grid.addWidget(b, i // 3, i % 3)
            self.annot_buttons[tool] = b
        self.annot_buttons["fix_classify"] = cb  # in the class row, enabled with the others
        more = QToolButton()
        more.setText(tr("更多"))
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(more)
        for tool, label in self.ANNOTATE_MORE:
            menu.addAction(tr(label), lambda t=tool: self.set_tool(t))
        menu.addSeparator()
        menu.addAction(tr("确认本区域全部自动颗粒…"), lambda: self.confirm_roi_all())
        more.setMenu(menu)
        more.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        n = len(self.ANNOTATE_TOOLS)
        grid.addWidget(more, n // 3, n % 3)
        ts.addLayout(grid)
        crow = QHBoxLayout()
        self.roi_check_btn = QPushButton(tr("检查漏圈"))
        self.roi_check_btn.setToolTip(tr("用另外几种分割方法找这个区域里还没圈的对象，在图上用绿圈标出"))
        self.roi_check_btn.clicked.connect(lambda: self.check_roi())
        self.roi_confirm_btn = QPushButton(tr("逐个确认"))
        self.roi_confirm_btn.setCheckable(True)
        self.roi_confirm_btn.setToolTip(tr("橙点是自动找到、还没人看过的颗粒：点一下确认它是对的。没确认的颗粒训练时只算一半，也不用来检验新模型"))
        self.roi_confirm_btn.toggled.connect(lambda on: self._fix_toggled("fix_confirm", on))
        self.roi_done_btn = QPushButton(tr("本区域已标完 ✓"))
        self.roi_done_btn.setCheckable(True)
        self.roi_done_btn.setToolTip(tr("这个区域里的颗粒全部标出来了：可以用来训练"))
        self.roi_done_btn.toggled.connect(self._roi_done_toggled)
        crow.addWidget(self.roi_check_btn)
        crow.addWidget(self.roi_confirm_btn)
        crow.addWidget(self.roi_done_btn)
        ts.addLayout(crow)
        # ③ training
        ts.addWidget(self._step_head("③", "训练", "本机：在这台电脑上训练，图像不离开本机，几分钟。在线 GPU：上传到训练服务器训练（更大的训练），"
                                                 "训练完即删除；客户的图像需要该组织同意。训练完成后自动用新模型分割这张图，回到“分割”看结果。"))  # fmt: skip
        wrow = QHBoxLayout()
        self.train_local_btn = QPushButton(tr("本机"))
        self.train_online_btn = QPushButton(tr("在线 GPU"))
        self._train_where = QButtonGroup(self)
        for b in (self.train_local_btn, self.train_online_btn):
            b.setObjectName("toggle")
            b.setCheckable(True)
            self._train_where.addButton(b)
            wrow.addWidget(b)
        self.train_local_btn.setChecked(True)
        from vexel.ui.train_panel import cloud_possible

        online = cloud_possible()
        self.train_online_btn.setEnabled(online)
        self.train_online_btn.setToolTip(tr("在更强的 GPU 上训练（Modal 或训练服务器），图像上传后训练完即删除；第一次会请你连接 Modal 账号") if online
                                         else tr("还没有设置在线训练：安装 modal（uv sync --extra cloud）后可连接 Modal 账号，或设置训练服务器（VEXEL_TRAIN_WORKER_URL）"))  # fmt: skip
        ts.addLayout(wrow)
        self._train_where.buttonToggled.connect(lambda *_: self._update_train_section())
        row = QHBoxLayout()
        self.train_quality = QComboBox()
        self.train_quality.addItem(tr("快速（几分钟）"), "quick")
        self.train_quality.addItem(tr("标准（更准，时间约三倍）"), "standard")
        if online:
            self.train_quality.addItem(tr("云端 GPU（更大的训练，图像上传到训练服务器）"), "cloud")
        self.train_quality.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.train_quality.setMinimumContentsLength(6)
        self.train_quality.setVisible(self._advanced())  # how long to train: expert mode
        self.train_quality.currentIndexChanged.connect(lambda *_: self._update_train_section())
        self.train_btn = QPushButton(tr("开始训练"))
        self.train_btn.setObjectName("primary")
        self.train_btn.clicked.connect(lambda: self.train_model())
        row.addWidget(self.train_quality, 1)
        row.addWidget(self.train_btn, 1)
        ts.addLayout(row)
        self.train_info = muted("")
        self.train_info.setWordWrap(True)
        ts.addWidget(self.train_info)
        srow = QHBoxLayout()
        self.trainset_info = muted("")
        self.trainset_info.setWordWrap(True)
        self.trainset_info.setToolTip(tr("训练集：这台电脑上本组织的全部训练区域，来自任何一张图。训练用整个训练集；"
                                         "测试图按整张图分开并固定，只用来检验，各版本模型都在同一批测试图上比较。客户的图像只存在本机。"))  # fmt: skip
        self.trainset_add_btn = QPushButton(tr("加入训练集"))
        self.trainset_add_btn.setToolTip(tr("把这张图可用的训练区域加入训练集，先不训练：可以在几张图上标完再一起训练"))
        self.trainset_add_btn.clicked.connect(lambda: self.add_to_trainset())
        srow.addWidget(self.trainset_info, 1)
        srow.addWidget(self.trainset_add_btn)
        ts.addLayout(srow)
        prow = QHBoxLayout()
        self.train_progress = QProgressBar()
        self.train_progress.setTextVisible(True)
        self.train_cancel_btn = QPushButton(tr("取消"))
        self.train_cancel_btn.clicked.connect(self.cancel_training)
        prow.addWidget(self.train_progress, 1)
        prow.addWidget(self.train_cancel_btn)
        self.train_progress_row = QWidget()
        self.train_progress_row.setLayout(prow)
        self.train_progress_row.hide()
        ts.addWidget(self.train_progress_row)
        self.train_result = muted("")
        self.train_result.setWordWrap(True)
        self.train_result.hide()
        ts.addWidget(self.train_result)
        self.train_use_btn = QPushButton(tr("用新模型重测本图"))
        self.train_use_btn.clicked.connect(lambda: self.run_model_particles())
        self.train_use_btn.hide()
        ts.addWidget(self.train_use_btn)
        v.addWidget(self.train_section)

    def _train_quality_choice(self) -> str:
        """Where and how long to train: the online GPU when chosen, else the quality (expert mode) or quick."""
        if self.train_online_btn.isChecked() and self.train_online_btn.isEnabled():
            return "cloud"
        q = self.train_quality.currentData() or "quick"
        return "quick" if q == "cloud" else q


    # -- particle classes (vexel.packs.sem.classes) ---------------------------------------------------

    def _class_names(self) -> list[str]:
        from vexel.packs.sem.classes import names

        return names(self.ms) if self.ms is not None else ["颗粒"]

    def current_class(self) -> int:
        """The class (1..) new particles get."""
        k = self.class_pick.currentData() if hasattr(self, "class_pick") else None
        return int(k) if k else 1

    def select_class(self, k: int) -> bool:
        i = self.class_pick.findData(int(k))
        if i < 0:
            return False
        self.class_pick.setCurrentIndex(i)
        return True

    def _class_key(self, k: int) -> None:
        if self.seg_page_name == "train" and self.select_class(k):
            self.statusBar().showMessage(tr(f"当前类别：{self._class_names()[k - 1]}"), 3000)

    def _class_chosen(self) -> None:
        if getattr(self, "_class_sync", False):
            return
        self._chosen_class = self.current_class()

    def _sync_class_pick(self) -> None:
        """The class list in ② (with each class's colour)."""
        if not hasattr(self, "class_pick"):
            return
        from qtpy.QtGui import QColor, QIcon, QPixmap

        from vexel.packs.sem.classes import colour

        names = self._class_names()
        want = min(max(getattr(self, "_chosen_class", 1), 1), len(names))
        self._class_sync = True
        self.class_pick.clear()
        for k, n in enumerate(names, start=1):
            pm = QPixmap(12, 12)
            pm.fill(QColor(colour(k)))
            self.class_pick.addItem(QIcon(pm), f"{k}  {tr(n)}", k)
        self.class_pick.setCurrentIndex(want - 1)
        self._pick_names = list(names)
        self._class_sync = False

    def set_classes(self, names: list[str], remap: dict[int, int] | None = None) -> list[str]:
        """The record's classes (undoable); the particle measurements' corrections follow
        (``remap``: old class -> new class, for a deleted class), and the list becomes the one new
        records start from."""
        from vexel.packs.sem.classes import check, set_shared

        if self.ms is None:
            return []
        names = check(names)
        self._push_undo()
        self.ms.classes = [] if names == ["颗粒"] else list(names)
        for a in self.ms.analyses:
            if a.recipe != "particles":
                continue
            a.classes = list(names) if len(names) >= 2 else []
            if remap:
                for e in a.edits:
                    if e.get("cls"):
                        e["cls"] = remap.get(int(e["cls"]), int(e["cls"]))
        try:
            set_shared(names)
        except OSError:
            pass
        self._changed()
        self._sync_class_pick()
        return names

    def add_class(self, name: str | None = None) -> int | None:
        """A new class (named in a dialog unless ``name``); it becomes the current one."""
        names = self._class_names()
        if name is None:
            text, ok = QInputDialog.getText(self, tr("添加类别"), tr("新类别的名字（例如 团聚体、杂质、棒状颗粒）："))
            if not ok or not text.strip():
                return None
            name = text.strip()
        try:
            self.set_classes(names + [name])
        except ValueError as e:
            self.say(tr(f"不能添加：{e}"))
            return None
        k = len(names) + 1
        self._chosen_class = k
        self.select_class(k)
        self.say(tr(f"已添加类别 {k}：{name}。新标出的颗粒属于它；“改类别”可以改已有的颗粒"))
        return k

    def rename_class(self, name: str | None = None, k: int | None = None) -> bool:
        names = self._class_names()
        k = k or self.current_class()
        if name is None:
            text, ok = QInputDialog.getText(self, tr("重命名类别"), tr("新名字："), text=names[k - 1])
            if not ok or not text.strip():
                return False
            name = text.strip()
        new = list(names)
        new[k - 1] = name
        try:
            self.set_classes(new)
        except ValueError as e:
            self.say(tr(f"不能重命名：{e}"))
            return False
        self.select_class(k)
        return True

    def remove_class(self, k: int | None = None, *, ask: bool = True) -> bool:
        """Delete a class: its particles become class 1 (the first one cannot be deleted)."""
        names = self._class_names()
        k = k or self.current_class()
        if k <= 1 or k > len(names):
            self.say(tr("第一个类别不能删除（可以重命名）"))
            return False
        if ask and QMessageBox.question(self, tr("删除类别"), tr(f"删除类别“{names[k - 1]}”？属于它的颗粒改为“{names[0]}”（可撤销）")) != QMessageBox.StandardButton.Yes:
            return False
        remap = {k: 1} | {j: j - 1 for j in range(k + 1, len(names) + 1)}
        self._chosen_class = 1
        self.set_classes(names[: k - 1] + names[k:], remap)
        return True

    def start_roi_annotation(self) -> None:
        """用颗粒训练模型: open the training section and draw a training region."""
        if self.ms is None:
            return
        if self.seg_page_name != "train":
            self.set_seg_page("train")
        self._train_hint = True
        self.set_tool("train_roi")
        self.say(tr("框选一个训练区域（约 10–30 个颗粒）：在图上点两个对角"))

    def add_training_roi(self, box: list[float]) -> Any:
        """A training region: a particle measurement of the box, pre-filled by the current particle
        method (or my model), to be corrected until every particle inside is outlined."""
        from vexel.packs.sem.analysis import RECIPES

        params = dict(self._recipe_params()) if self._cur_recipe() == "particles" else {}
        prep = self._prep_steps() if self._cur_recipe() == "particles" else []
        ref = self._particle_model()
        if ref:
            params["model"] = ref
        RECIPES["particles"].resolve(params)
        from vexel.packs.sem import outlines as O

        src = self._finetune_spec()
        self._push_undo()
        if src is not None:  # 微调: the region starts from the automatic result (its method, settings, preprocessing)
            spec = self.ms.add_analysis("particles", box, prep=list(src.prep), preset=src.preset, **dict(src.params))
            spec.outlines = src.outlines
        else:
            spec = self.ms.add_analysis("particles", box, prep=prep, preset=self.recipe.currentData() if self._cur_recipe() == "particles" else "", **params)
            spec.outlines = O.store(np.zeros(self.image.shape[:2], np.int32))  # empty: nothing pre-filled
        spec.purpose = "train"
        names = self._class_names()
        spec.classes = list(names) if len(names) >= 2 else []
        spec.name = tr(f"训练区域 {len(self._rois())}") + (tr("（自动结果+修正）") if src is not None else "")
        self._auto_select = spec.id
        self._changed()
        self.start_correcting(spec.id)
        self.say(tr(f"已加入 {spec.name}"))  # what to do next: the line under ③ and the ⓘ of ②
        return spec

    def _roi_selected(self, row: int) -> None:
        rois = self._rois()
        if 0 <= row < len(rois):
            idx = next(i for i, a in enumerate(self.ms.analyses) if a.id == rois[row].id)
            if self.auto_list.currentRow() != idx:
                self.auto_list.setCurrentRow(idx)
        self._update_train_section()
        self._redraw_auto()  # the selected region and its particles highlighted

    def select_training_roi(self, k: int) -> Any:
        """Select training region ``k`` (0-based, in the list's order)."""
        rois = self._rois()
        if not 0 <= k < len(rois):
            return None
        self.roi_list.setCurrentRow(k)
        self._roi_selected(k)
        return self._selected_roi()

    def delete_training_roi(self) -> Any:
        """Delete the selected training region with the particles outlined in it (they are its
        corrections, so they leave the training data with it). Undoable."""
        spec = self._selected_roi()
        if spec is None or self.ms is None or self._train_thread is not None:
            return None
        self._push_undo()
        self.ms.analyses = [a for a in self.ms.analyses if a.id != spec.id]
        self._roi_missing.pop(spec.id, None)
        if self.view.tool.startswith("fix_"):
            self.set_tool("pan")
        self.clear_examples()
        rest = self._rois()
        if rest:  # the next region is selected, so Delete can go on
            idx = next(i for i, a in enumerate(self.ms.analyses) if a.id == rest[-1].id)
            self._auto_select = self.ms.analyses[idx].id
        self._changed()
        self.say(tr(f"已删除{spec.name or tr('训练区域')}和其中标注的颗粒（可撤销）"))
        return spec

    def _selected_roi(self) -> Any:
        spec = self._shown_analysis()
        return spec if spec is not None and spec.purpose == "train" else None

    def check_roi(self) -> list[tuple[float, float]]:
        """可能漏圈: objects in the selected training region that other methods find but nobody
        outlined, marked on the image."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.annotate import missing_candidates

        spec = self._selected_roi()
        if spec is None or self.image is None:
            return []
        res = measure_io.processed(self.ms, self.image)
        p = spec.params
        found = missing_candidates(spec, res.seg, res.mask, self.ms.image.get("crop_rows"), min_diameter=float(p.get("min_diameter", 6.0)))
        self._examples = {"yes": [list(f) for f in found], "no": []}
        self.view.show_examples(self._examples["yes"], [])
        self.say(tr(f"可能漏圈 {len(found)} 处（图上的绿圈）：是颗粒就用点选添加或画笔添加，不是就忽略") if found else tr("没有发现漏圈的颗粒"))
        self._roi_missing = {spec.id: len(found)}
        self._update_train_section()
        return found

    _roi_missing: dict[int, int] = {}
    _review_cache: dict[Any, Any] = {}

    def review_state(self, spec: Any = None) -> tuple[int, int, list[list[float]]]:
        """(particles, of them reviewed, centres of the unreviewed ones in image pixels) of a
        training region (default: the selected one); cached until its corrections change."""
        from scipy import ndimage as ndi

        from vexel.packs.sem import measure_io
        from vexel.packs.sem.annotate import particle_review, unreviewed_ids

        spec = spec or self._selected_roi()
        if spec is None or self.image is None or self.ms is None:
            return 0, 0, []
        key = (spec.id, json.dumps(spec.edits, sort_keys=True, default=str), bool(spec.outlines), json.dumps(spec.params, sort_keys=True, default=str))
        if key in self._review_cache:
            return self._review_cache[key]
        res = measure_io.processed(self.ms, self.image)
        got, (X0, Y0, _X1, _Y1) = particle_review(spec, res.seg, res.mask, self.ms.image.get("crop_rows"))
        n = int(got.labels.max()) if got.labels.size else 0
        ids = unreviewed_ids(got.labels, got.reviewed)
        centres = ndi.center_of_mass(np.ones_like(got.labels), got.labels, ids) if ids else []
        out = (n, n - len(ids), [[float(cx) + X0, float(cy) + Y0] for cy, cx in centres])
        self._review_cache = {key: out}  # one region at a time: cheap to keep, never stale
        return out

    def show_unreviewed(self) -> int:
        """Amber dots on the selected region's particles that nobody reviewed; returns how many."""
        n, rev, pts = self.review_state()
        self.view.show_examples([], [], pts)
        if n:
            self.say(tr(f"这个区域 {n} 个颗粒，已看过 {rev} 个；橙点是还没确认的") if pts else tr(f"这个区域的 {n} 个颗粒都看过了"))
        self._update_train_section()
        return len(pts)

    def confirm_roi_all(self, ask: bool = True) -> int:
        """确认本区域全部自动颗粒: every particle in the selected region counts as reviewed (one
        ``confirm`` edit over the region). Returns how many were not reviewed before."""
        spec = self._selected_roi()
        if spec is None:
            self.say(tr("先选中一个训练区域"))
            return 0
        _n, _rev, pts = self.review_state(spec)
        if not pts:
            self.say(tr("这个区域没有待确认的颗粒"))
            return 0
        if ask and QMessageBox.question(self, tr("确认全部"), tr(f"确认这个区域里 {len(pts)} 个自动找到的颗粒都看过、都是对的？"
                                                                 "确认后它们和手画的一样当作真值，用来训练和检验新模型。")) != QMessageBox.StandardButton.Yes:  # fmt: skip
            return 0
        x0, y0, x1, y1 = spec.region
        self.add_particle_edit({"kind": "confirm", "polygon": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]})
        if self.view.tool == "fix_confirm":
            self.show_unreviewed()
        self.say(tr(f"已确认 {len(pts)} 个颗粒（可撤销）"))
        return len(pts)

    def _roi_done_toggled(self, on: bool) -> None:
        spec = self._selected_roi()
        if spec is None or spec.checked == on:
            return
        self._push_undo()
        spec.checked = on
        if on:
            self.clear_examples()
        self._auto_select = spec.id
        self._changed()

    def _update_train_section(self) -> None:
        """The training section: its regions, what is still to do, and whether training can start."""
        if not hasattr(self, "train_section"):
            return
        from vexel.packs.sem.annotate import usable

        if getattr(self, "_pick_names", None) != self._class_names():
            self._sync_class_pick()
        self._update_my_model_card()
        rois = self._rois()
        running = self._train_thread is not None
        self.roi_list.blockSignals(True)
        self.roi_list.clear()
        sel = self._selected_roi()
        for k, r in enumerate(rois, start=1):
            an = next((a for a in self.analyses if a.spec.id == r.id), None)
            n = int(an.value("particles") or 0) + int(an.value("at_border") or 0) if an is not None and not an.error else 0
            miss = self._roi_missing.get(r.id)
            u = usable(r)
            state = tr("已标完 ✓") if u == "complete" else tr("部分标注（只训练）") if u == "partial" else tr("未完成")
            seen = ""
            for key, (nn, rv, _p) in self._review_cache.items():
                if key[0] == r.id and nn and rv < nn:
                    seen = tr(f" · 已看过 {rv}/{nn}")
            self.roi_list.addItem(tr(f"区域 {k} · {n} 个颗粒 · {state}") + seen + (tr(f" · 可能漏圈 {miss}") if miss else ""))
            if sel is not None and r.id == sel.id:
                self.roi_list.setCurrentRow(k - 1)
        self.roi_list.blockSignals(False)
        self.roi_list.setVisible(bool(rois))
        row_h = self.roi_list.sizeHintForRow(0) if rois else 24
        self.roi_list.setFixedHeight(min(4, max(1, len(rois))) * max(row_h, 20) + 2 * self.roi_list.frameWidth() + 4)
        done = sum(bool(usable(r)) for r in rois)
        need = self.MIN_TRAIN_ROIS
        self.roi_count.setText(tr(f"可用 {done} / {need}") if rois else tr(f"至少 {need} 个"))
        for b in self.annot_buttons.values():
            b.setEnabled(sel is not None and not running)
        self.roi_check_btn.setEnabled(sel is not None and not running)
        self.roi_delete_btn.setVisible(bool(rois))
        self.roi_delete_btn.setEnabled(sel is not None and not running)
        self.roi_done_btn.setEnabled(sel is not None and not running)
        self.roi_done_btn.blockSignals(True)
        self.roi_done_btn.setChecked(bool(sel is not None and sel.checked))
        self.roi_done_btn.blockSignals(False)
        self.roi_add_btn.setEnabled(self.ms is not None and not running)
        ready = self._has_training_data()
        if running:
            self.train_info.setText("")
        elif not rois:
            self.train_info.setText(tr("先框选第一个训练区域"))
        elif sel is not None and not usable(sel):
            self.train_info.setText(tr("标完这个区域后点“本区域已标完”"))
        elif not ready and done >= need:
            self.train_info.setText(tr("还要一个标完的区域，用来检验新模型"))
        elif not ready:
            self.train_info.setText(tr(f"再框选 {need - done} 个区域"))
        else:
            est = self._train_estimate()
            self.train_info.setText(tr("可以训练") + (" · " + tr(est) if est else ""))
        self.train_section.set_badge("")
        self.train_btn.setEnabled(ready and not running)
        self.train_quality.setEnabled(not running)
        self.trainset_info.setText(self.trainset_text())
        self.trainset_add_btn.setEnabled(done > 0 and not running)
        self.roi_suggest_btn.setEnabled(self.ms is not None and not running)

    def _train_estimate(self) -> str:
        """Where 开始训练 will train, about how long and how much (shown before it starts)."""
        from vexel.ui.train_panel import base_checkpoint, describe, estimate

        start = self.seg_model.currentData() or self._particle_model()
        from vexel.packs.sem.annotate import usable

        n = sum(bool(usable(r)) for r in self._rois())
        key = (self._train_quality_choice(), n, start)
        if getattr(self, "_train_estimate_cache", (None, ""))[0] != key:
            try:
                text = describe(estimate(key[0], n, start, base_checkpoint(start)))
            except Exception:  # noqa: BLE001 - an estimate must never stop training
                text = ""
            self._train_estimate_cache = (key, text)
        return self._train_estimate_cache[1]

    def _training_samples(self) -> list[Any]:
        from vexel.packs.sem.annotate import split_samples

        if self.ms is None or self.image is None:
            return []
        return split_samples(self.ms, self.image, Path(self.path).name if self.path else "")[0]

    def train_model(self, *, license: str | None = None, customer: bool | None = None, quality: str | None = None, wait: bool = False) -> Any:
        """Train a particle model on the complete training regions (and corrected particles), in a
        worker thread unless ``wait``; part of the regions is held back to compare the new model with
        the classical method. Asks for the images' licence and owner unless given."""
        from vexel.packs.sem.analysis import RECIPES, particle_base_labels
        from vexel.packs.sem.annotate import split_samples
        from vexel.packs.sem.objects import particles
        from vexel.ui.train_panel import TrainJob, base_checkpoint, torch_missing

        why = torch_missing()
        if why:
            QMessageBox.information(self, tr("训练模型"), tr(why))
            return None
        if self.ms is None or self.image is None or not self._has_training_data():
            self.say(tr("还不能训练：至少要三个可用的训练区域，其中一个标完"))
            return None
        train, test, notes = split_samples(self.ms, self.image, Path(self.path).name if self.path else "")
        if not train:
            self.say(tr("还不能训练：至少要三个可用的训练区域，其中一个标完"))
            return None
        asked = self._ask_license(license, customer)
        if asked is None:
            return None
        license, customer = asked
        # the classical method on the held-back parts: the training regions' own method, without a model
        from vexel.packs.sem.annotate import classical_labels, classical_params

        roi = next((r for r in self._rois() if r.checked), None)
        classical = [classical_labels(smp.image, classical_params(roi)) for smp in test]
        sha = self.ms.image.get("sha256") or ""
        for smp in train + test:
            smp.group, smp.pixel_size = sha, getattr(self.ms.scale, "pixel_size", None)
        stamp = None
        any_customer = bool(customer)
        if sha:  # Q3: this image's regions go into the training set; training uses all of it
            from vexel.train.trainset import TrainSet, training_data

            try:
                ts, added = self._add_to_trainset(license, bool(customer))
                train, test, classical, more = training_data(ts, sha, train, test, classical)
                notes += more
                stamp = ts.stamp()
                any_customer = any_customer or ts.summary()["customer"]
                if added["split"] == "test":
                    self.say(tr("这张图是训练集的测试图：它的区域只用来检验新模型，不参与训练"))
            except (OSError, ValueError) as e:
                self.say(tr(f"没有加入训练集（{e}）：只用这张图训练"))
        if not train:
            self.say(tr("训练集里还没有训练图：这张图是测试图，先在另一张图上标注训练区域"))
            return None
        quality = quality or self._train_quality_choice()
        if quality == "cloud" and not wait and not self.ensure_cloud():
            return None
        consent = False
        if quality == "cloud" and any_customer:
            consent = QMessageBox.question(self, tr("训练模型"), tr("云端训练会把训练集里的图像上传到训练服务器（训练完即删除），其中有客户的图像。该组织是否已同意？")) == QMessageBox.StandardButton.Yes
            if not consent:
                self.say(tr("没有该组织的同意，不能上传到云端；可以选本机训练"))
                return None
        start = self.seg_model.currentData() or self._particle_model()  # 继续微调: from the model shown in ②
        from vexel.ui.train_panel import my_model

        current = self.seg_model.currentData() or my_model()  # the model in use: the new one must not be worse than it
        names = self._class_names()
        job = TrainJob(train, license=license, customer=any_customer, quality=quality, base=base_checkpoint(start), test=test,
                       classical=classical, base_ref=start, consent=consent, classes=names if len(names) >= 2 else None,
                       current_ref=current or None, trainset=stamp)  # fmt: skip
        self.train_result.hide()
        self.train_use_btn.hide()
        self.train_progress.setRange(0, 0)
        self.train_progress.setFormat(tr("准备数据…"))
        self.train_progress_row.show()
        self.train_section.set_open(True)
        job.progress.connect(self._train_log)
        job.epoch.connect(self._train_epoch)
        job.done.connect(self._train_done)
        job.failed.connect(self._train_failed)
        self._train_job = job
        if wait:
            job.run()
            return self.last_training
        self._train_thread = QThread()
        job.moveToThread(self._train_thread)
        self._train_thread.started.connect(job.run)
        self.task_bar.begin("train", tr("正在训练模型：准备数据"))
        self._train_thread.start()
        self._update_train_section()
        return None

    def _ask_license(self, license: str | None, customer: bool | None) -> tuple[str, bool] | None:
        """The images' licence and whether they are a customer's: given, else as the training set
        has them for this image, else asked. None: the person cancelled."""
        from vexel.train.trainset import TrainSet

        known = TrainSet.open().images.get((self.ms.image.get("sha256") or "") if self.ms is not None else "") or {}
        if license is None:
            license = known.get("license")
        if customer is None and "customer" in known:
            customer = bool(known["customer"])
        if license is None:
            lic, ok = QInputDialog.getText(self, tr("训练模型"), tr("这些图像的许可证或归属（谁的图，能否用于训练）："), text=tr("本单位自有"))
            if not ok or not lic.strip():
                return None
            license = lic.strip()
        if customer is None:
            customer = QMessageBox.question(self, tr("训练模型"), tr("这是客户（其他组织）的图像吗？在这台电脑上训练不受影响；以后上传到云端训练需要该组织同意。")) == QMessageBox.StandardButton.Yes
        return license, bool(customer)

    def _add_to_trainset(self, license: str, customer: bool) -> tuple[Any, dict[str, Any]]:
        from vexel.packs.sem.annotate import region_items
        from vexel.train.trainset import TrainSet

        ts = TrainSet.open()
        added = ts.add(self.ms.image["sha256"], Path(self.path).name if self.path else self.ms.image.get("file", ""), region_items(self.ms, self.image),
                       license=license, customer=customer, pixel_size=getattr(self.ms.scale, "pixel_size", None),
                       class_names=self._class_names())  # fmt: skip
        return ts, added

    def add_to_trainset(self, *, license: str | None = None, customer: bool | None = None) -> dict[str, Any] | None:
        """加入训练集: this image's usable training regions go into the organisation's training set
        (``vexel.train.trainset``) without training; a later training uses them with any image's."""
        from vexel.packs.sem.annotate import usable

        if self.ms is None or self.image is None or not self.ms.image.get("sha256"):
            return None
        if not any(usable(r) for r in self._rois()):
            self.say(tr("这张图还没有可用的训练区域"))
            return None
        asked = self._ask_license(license, customer)
        if asked is None:
            return None
        try:
            ts, added = self._add_to_trainset(*asked)
        except (OSError, ValueError) as e:
            self.say(tr(f"没有加入训练集：{e}"))
            return None
        where = tr("测试图（只用来检验）") if added["split"] == "test" else tr("训练图")
        self.say(tr(f"已加入训练集：{added['added']} 个区域，这张图是{where}"))
        self._update_train_section()
        return added

    def trainset_text(self) -> str:
        """One line about the training set and this image's place in it."""
        from vexel.train.trainset import TrainSet

        try:
            ts = TrainSet.open()
        except ValueError:
            return ""
        s = ts.summary()
        if not s["regions"]:
            return tr("训练集：空")
        text = tr(f"训练集：{s['images']} 张图、{s['regions']} 个区域 · 测试图 {s['test_images']} 张")
        sha = self.ms.image.get("sha256") if self.ms is not None else None
        if sha and sha in ts.images:
            text += tr("；这张图是测试图") if ts.split_of(sha) == "test" else tr("；这张图在训练集里")
        return text

    def _run_tool(self, title: str, cmd: list[str], text: str, timeout_s: int = 900) -> tuple[bool, str]:
        """Run a command (Modal login or deploy) with a busy dialog that can be cancelled."""
        from vexel.ui.train_panel import run_tool

        return run_tool(self, title, cmd, text, timeout_s)

    def ensure_cloud(self) -> bool:
        """Before 在线 GPU: Modal connected and deployed, or a training server set up (``train_panel.ensure_cloud``)."""
        from vexel.ui.train_panel import ensure_cloud

        return ensure_cloud(self, self._run_tool, self.say, lambda m: self.statusBar().showMessage(m, 5000))

    def cancel_training(self) -> None:
        if self._train_job is not None:
            self._train_job.cancelled = True
            self.train_progress.setFormat(tr("正在取消…"))

    def _train_log(self, line: str) -> None:
        self.statusBar().showMessage(line, 8000)

    def _train_epoch(self, k: int, n: int) -> None:
        self.train_progress.setRange(0, n)
        self.train_progress.setValue(k)
        self.train_progress.setFormat(tr(f"训练中：第 {k} / {n} 轮"))
        self.task_bar.begin("train", tr(f"正在训练模型：第 {k} / {n} 轮"), n)
        self.task_bar.progress("train", k, n)

    def _train_finish_thread(self) -> None:
        if self._train_thread is not None:
            self._train_thread.quit()
            self._train_thread.wait()
        self._train_thread, self._train_job = None, None
        self.train_progress_row.hide()
        self.task_bar.end("train")

    def _train_done(self, res: dict[str, Any]) -> None:
        self._train_finish_thread()
        self.last_training = res
        self._models_changed()  # offers the new model in the settings (and forgets the cached choice)
        self._pmodel = False  # 我的模型 is looked up again: the new one when it was switched in
        from vexel.ui.train_panel import training_summary

        self.train_result.setText(training_summary(res))
        if res.get("cost_usd") is not None:
            self.train_result.setText(self.train_result.text() + tr(f"（Modal 费用约 {res['cost_usd']:.2f} 美元）"))
        self.train_result.show()
        self.train_use_btn.setVisible(bool(res["enabled"]))
        self._update_train_section()
        self.say(tr("训练完成"))
        self._show_trained_result(res)

    def _show_trained_result(self, res: dict[str, Any]) -> Any:
        """显示新的结果: the new model segments this image (the region chosen in ③), replacing the
        earlier particle results (undo brings them back), and 分割 shows it with 继续微调 / 保存模型."""
        if self.ms is None or self.image is None:
            return None
        i = self.recipe.findData("particles")
        if self._cur_recipe() != "particles" and i >= 0:
            self._method_chosen = True
            self.recipe.setCurrentIndex(i)
        self._method_chosen = True
        self._show_recipe()  # the model list now has the new model
        self.set_seg_page("segment")
        if self.seg_model.findData(res["ref"]) < 0:
            return None
        old = {a.id for a in self.ms.analyses if a.recipe == "particles" and a.purpose != "train"}
        if old:
            self._push_undo()
            self.ms.analyses = [a for a in self.ms.analyses if a.id not in old]
            self._shown_spec = None
            self._changed()
        self.select_seg_model(res["ref"])
        # the model is passed with the run: the panel may have shown a training region's settings meanwhile
        an = self.run_analysis("particles", **{**self._recipe_params(), "model": res["ref"]})
        t = res.get("test")
        name = res["ref"].split("@")[-1]
        text = tr(f"新模型 {name}") + (tr(f"：F1 {t['model']['f1']:.2f}（经典方法 {t['classical']['f1']:.2f}）") if t else "")
        if res.get("gate"):
            from vexel.train.gate import describe

            text += "<br>" + tr(describe(res["gate"], has_current=bool(t and "current" in t)))
        self.train_outcome_text.setText(f"<b>{text}</b>")
        self.keep_model_btn.setEnabled(not res.get("enabled"))
        self.keep_model_btn.setText(tr("已是我的模型") if res.get("enabled") else tr("保存模型"))
        self.train_outcome.show()
        self.improve_row.hide()
        return an

    def _train_failed(self, why: str) -> None:
        self._train_finish_thread()
        self.train_result.setText(tr("训练没有完成：") + tr(why))
        self.train_result.show()
        self._update_train_section()

    _before_3d: int | None = None

    def _toggle_3d(self) -> None:
        """三维 opens the 3D page; a second click goes back to the step it was opened from."""
        if self.tabs.currentIndex() == TAB_3D:
            back = self._before_3d if self._before_3d is not None and self._before_3d != TAB_3D else TAB_MEASURE
            self.tabs.setCurrentIndex(back)
        else:
            self._before_3d = self.tabs.currentIndex()
            self.tabs.setCurrentIndex(TAB_3D)
        self.step_buttons[TAB_3D].setChecked(self.tabs.currentIndex() == TAB_3D)

    def _fix_toggled(self, tool: str, on: bool) -> None:
        if on:
            self.set_tool(tool)
        elif self.view.tool == tool:
            self.set_tool("pan")
        if tool == "fix_confirm":
            if on:
                self.show_unreviewed()
            else:
                self.view.show_examples([], [])

    def _fix_checked(self, on: bool) -> None:
        spec = self._shown_analysis()
        if spec is None or spec.checked == on:
            return
        self._push_undo()
        spec.checked = on
        self._auto_select = spec.id
        self._changed()

    def _update_fix_box(self) -> None:
        from vexel.packs.sem.examples import OBJECT_RECIPES

        spec = self._shown_analysis()
        an = next((a for a in self.analyses if spec is not None and a.spec.id == spec.id), None)
        show = spec is not None and spec.recipe == "particles" and an is not None and not an.error
        self.fix_box.setVisible(show)
        self.fix_checked.setVisible(spec is not None and spec.purpose != "train")
        self.fix_section.setVisible(self._advanced() and spec is not None and spec.purpose != "train" and an is not None and not an.error
                                    and spec.recipe in OBJECT_RECIPES)  # fmt: skip
        self.fix_section.set_badge(tr(f"{len(spec.edits)} 处修正") if spec is not None and spec.edits else (tr("已核对") if spec is not None and spec.checked else ""))
        self._update_train_section()
        if not show:
            if self.view.tool.startswith("fix_"):
                self.set_tool("pan")
            return
        st = an.extra.get("edit_status", [])
        missed = sum(x != "applied" for x in st)
        self.fix_info.setText(tr(f"修正 {len(spec.edits)} 处") + (tr(f"（{missed} 处没有作用）") if missed else "") if spec.edits else tr("还没有修正"))
        self.fix_checked.blockSignals(True)
        self.fix_checked.setChecked(spec.checked)
        self.fix_checked.blockSignals(False)

    def export_training(self, path: str | Path, *, license: str, customer: bool) -> tuple[str, int]:
        """This image's corrected or checked particle measurements as a training bundle."""
        from vexel.packs.sem.annotate import samples
        from vexel.train.bundle import Bundle, BundleError, write

        if self.ms is None or self.image is None:
            raise BundleError("no image")
        smp = samples(self.ms, self.image, Path(self.path).name if getattr(self, "path", None) else "")
        if not smp:
            raise BundleError(tr("没有修正过或核对过的颗粒测量"))
        return write(path, Bundle("sem_particles", ["particles"], license, customer, smp, f"SEM window, {len(smp)} measurement(s)")), len(smp)

    def _export_training_dialog(self) -> None:
        from vexel.packs.sem.annotate import annotated

        if self.ms is None or not annotated(self.ms):
            QMessageBox.information(self, tr("导出训练包"), tr("这张图还没有修正过或标为“已逐个核对”的颗粒测量。"))
            return
        lic, ok = QInputDialog.getText(self, tr("导出训练包"), tr("这些图像的许可证或归属（谁的图，能否用于训练）："), text=tr("本单位自有"))
        if not ok or not lic.strip():
            return
        customer = QMessageBox.question(self, tr("导出训练包"), tr("这是客户（其他组织）的图像吗？是的话，只有该组织同意才能在云端训练。")) == QMessageBox.StandardButton.Yes
        path, _ = QFileDialog.getSaveFileName(self, tr("导出训练包"), "particles-bundle.zip", "Zip (*.zip)")
        if not path:
            return
        from vexel.train.bundle import BundleError

        try:
            sha, n = self.export_training(path, license=lic.strip(), customer=customer)
        except (BundleError, OSError) as e:
            QMessageBox.warning(self, tr("导出训练包"), str(e))
            return
        self.say(tr(f"已导出 {n} 次测量到 {Path(path).name}（SHA-256 {sha[:12]}…）"))

    # -- ground truth: particle outlines as label images (packs/sem/outlines.py) ----------------

    def import_outlines(self, path: str | Path | None = None) -> Any:
        """Start a particle measurement of the whole micrograph from a label image (a machine
        draft, or ground truth saved earlier) and open the correction tools on it. ``path`` None:
        ask, starting at the file with this image's name in labels/ or labels_draft/ next to it."""
        from vexel.packs.sem import outlines as O

        if self.ms is None or self.image is None:
            return None
        if path is None:
            found = O.find_for(self.path) if self.path else None
            start = str(found or (self.path.parent if self.path else ""))
            path, _ = QFileDialog.getOpenFileName(self, tr("导入颗粒轮廓"), start, tr("标注图 (*.png *.tif *.tiff)"))
            if not path:
                return None
        try:
            lab = O.read(path, self.image.shape[:2])
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("导入颗粒轮廓"), str(e))
            return None
        crop = self.ms.image.get("crop_rows")
        n = int(np.unique(lab[:crop] if crop else lab).size - 1)
        if n <= 0:
            QMessageBox.warning(self, tr("导入颗粒轮廓"), tr("这张标注图在信息栏以上没有颗粒"))
            return None
        key = O.store(lab)
        self.clear_live_preview()
        self._push_undo()
        spec = self.ms.add_analysis("particles", None)
        spec.outlines = key
        spec.name = Path(path).name
        self.tabs.setCurrentIndex(TAB_AUTO)
        self._auto_select = spec.id
        self.set_region(None)
        self._changed()
        self.start_correcting(spec.id)
        self.say(tr(f"已从 {Path(path).name} 导入 {n} 个颗粒：逐个核对、修正，然后 文件 → 保存颗粒轮廓为标准答案"))
        return next((a for a in self.analyses if a.spec.id == spec.id), None)

    def _outline_spec(self) -> Any:
        """The particle measurement to save: the one shown, else the one started from imported
        outlines, else the only particle measurement."""
        spec = self._shown_analysis()
        if spec is not None and spec.recipe == "particles":
            return spec
        parts = [a for a in (self.ms.analyses if self.ms else []) if a.recipe == "particles" and a.purpose != "train"]
        return next((a for a in reversed(parts) if a.outlines), parts[0] if len(parts) == 1 else None)

    def save_outlines(self, path: str | Path | None = None, *, mark_checked: bool | None = None) -> Path | None:
        """Save the particle measurement's final particles (after the corrections) as a label image
        the size of the image file - ground truth for ``vexel sem benchmark``. ``path`` None: ask,
        starting at labels/<name>.png next to images/. Marks the measurement checked (asks first
        unless ``mark_checked``)."""
        from vexel.packs.sem import measure_io
        from vexel.packs.sem import outlines as O
        from vexel.packs.sem.annotate import particle_labels

        spec = self._outline_spec() if self.ms is not None and self.image is not None else None
        if spec is None:
            QMessageBox.information(self, tr("保存颗粒轮廓"), tr("先在“自动测量”里选中一次颗粒测量"))
            return None
        if not spec.checked:
            if mark_checked is None:
                mark_checked = QMessageBox.question(self, tr("保存颗粒轮廓"),
                                                    tr("标准答案应该每个颗粒都核对过。把这次测量标为“已逐个核对”并保存吗？")) == QMessageBox.StandardButton.Yes  # fmt: skip
            if not mark_checked:
                return None
        if path is None:
            start = O.save_path_for(self.path) if self.path else Path("labels.png")
            path, _ = QFileDialog.getSaveFileName(self, tr("保存颗粒轮廓"), str(start), tr("标注图 (*.png *.tif *.tiff)"))
            if not path:
                return None
        res = measure_io.processed(self.ms, self.image)
        try:
            lab, (X0, Y0, X1, Y1) = particle_labels(spec, res.seg, res.mask, self.ms.image.get("crop_rows"))
        except ValueError as e:
            QMessageBox.warning(self, tr("保存颗粒轮廓"), str(e))
            return None
        full = np.zeros(self.image.shape[:2], np.int32)
        full[Y0:Y1, X0:X1] = lab
        try:
            out = O.write(full, path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("保存颗粒轮廓"), str(e))
            return None
        if not spec.checked:
            self._push_undo()
            spec.checked = True
            self._auto_select = spec.id
            self._changed()
        n = int(np.unique(full).size - 1)
        self.say(tr(f"已保存 {n} 个颗粒的轮廓到 {out.name}"))
        nxt = self.next_unlabelled()
        if nxt is not None and not self._sync and QMessageBox.question(
                self, tr("保存颗粒轮廓"), tr(f"打开下一张还没有标准答案的图（{nxt.name}）并导入它的草稿吗？")) == QMessageBox.StandardButton.Yes:  # fmt: skip
            self.open_next_for_outlines(nxt)
        return out

    def next_unlabelled(self) -> Path | None:
        """The next image after this one in its folder without a saved label image in labels/."""
        from vexel.packs.sem import outlines as O
        from vexel.packs.sem.benchmark import IMAGE_EXT

        if not self.path:
            return None
        files = sorted(p for p in self.path.parent.iterdir() if p.suffix.lower() in IMAGE_EXT)
        after = [p for p in files if p.name > self.path.name] + [p for p in files if p.name < self.path.name]
        return next((p for p in after if not O.save_path_for(p).exists()), None)

    def open_next_for_outlines(self, path: str | Path) -> Any:
        """Open an image and start from its draft outlines (if there is one)."""
        if not self._sync:
            self._after_open = lambda: self._import_draft(path)
        if not self.open_path(path, wait=self._sync, plan=False):
            self._after_open = None
            return None
        return self._import_draft(path) if self._sync else None

    def _import_draft(self, path: str | Path) -> Any:
        from vexel.packs.sem import outlines as O

        draft = O.find_for(path)
        if draft is None:
            self.say(tr("这张图旁边没有颗粒轮廓草稿（labels_draft/）：选一种分割方法开始"))
            return None
        if self.ms is not None and any(a.outlines for a in self.ms.analyses):
            return None  # already started earlier: its record has the corrections
        return self.import_outlines(draft)

