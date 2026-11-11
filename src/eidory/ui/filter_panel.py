from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QColor
from eidory.ui.theme_colors import set_theme_style
from PySide6.QtWidgets import (
    QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMenu, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from eidory.core.ai_vision import (
    AI_CHARACTER_VISION_FIELD_VALUES, AI_VISION_FIELD_VALUES,
    AI_VISION_LIGHTING_VALUES, ai_vision_label,
)
from eidory.core.filter_engine import same_filter_criteria
from eidory.core.search_filters import (
    FilterGroup, FilterPlan, SearchFilter, SCORED_FILTER_KINDS,
    file_type_filter_label, orientation_filter_label, size_filter_label,
)
from eidory.ui.wrapping_layout import WrappingLayout


class ConditionNameButton(QPushButton):
    """Keep a stable preferred width while eliding long names in narrow columns."""

    def __init__(self, text):
        super().__init__(text)
        self.full_text = text

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self.full_text) + 12)
        return hint

    def minimumSizeHint(self):
        return QSize(24, self.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self.full_text, Qt.TextElideMode.ElideRight, max(0, self.width() - 10)))


class FilterEditorDialog(QDialog):
    def __init__(self, *, condition: SearchFilter | None, label_for: Callable,
                 pick_values: Callable, parent=None):
        super().__init__(parent)
        self.setWindowTitle("编辑筛选条件" if condition else "添加筛选条件")
        self.resize(440, 280)
        self.label_for = label_for
        self.pick_values = pick_values
        self._picked: SearchFilter | None = None
        self.result_filter: SearchFilter | None = None
        self.color = (255, 0, 0)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.kind_combo = QComboBox()
        for label, kind in [
            ("画面内容（语义）", "semantic"), ("文字信息（关键词）", "keyword"),
            ("画面颜色", "color"), ("相似图", "similar"), ("文件夹", "collection"),
            ("用户标签", "tag"), ("文件类型", "file_type"), ("方向", "orientation"),
            ("尺寸", "size"), ("状态", "status"), ("标记", "annotation"), ("AI 场景标签", "ai_scene"),
            ("AI 角色标签", "ai_character"),
        ]:
            self.kind_combo.addItem(label, kind)
        form.addRow("条件类型", self.kind_combo)
        self.text_input = QLineEdit()
        self.text_input.setMaxLength(500)
        self.text_input.setPlaceholderText("例如：飞机")
        form.addRow(self.text_input)
        self.value_combo = QComboBox()
        form.addRow(self.value_combo)
        self.pick_button = QPushButton("选择")
        form.addRow(self.pick_button)
        self.strength_box = QWidget()
        strength_layout = QVBoxLayout(self.strength_box)
        strength_layout.setContentsMargins(0, 0, 0, 0)
        self.strength_label = QLabel()
        strength_layout.addWidget(self.strength_label)
        strength_row = QHBoxLayout()
        strength_row.addWidget(QLabel("宽松"))
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(50)
        self.strength_slider.setAccessibleName("当前条件匹配强度")
        strength_row.addWidget(self.strength_slider, 1)
        strength_row.addWidget(QLabel("严格"))
        strength_layout.addLayout(strength_row)
        self.strength_box.setToolTip("每个条件独立设置。根据基础范围内的分数计算相对强度，不是识别概率；其他条件不会改变本项标准。")
        form.addRow(self.strength_box)
        layout.addLayout(form)
        self.help_label = QLabel()
        self.help_label.setWordWrap(True)
        layout.addWidget(self.help_label)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setProperty("role", "warning")
        layout.addWidget(self.error_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定条件")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.kind_combo.currentIndexChanged.connect(self._change_kind)
        self.pick_button.clicked.connect(self._pick)
        self.strength_slider.valueChanged.connect(self._update_strength)
        if condition is not None:
            kind = condition.kind
            if kind == "ai_vision":
                kind = "ai_character" if str(condition.value).startswith("character_") else "ai_scene"
            self.kind_combo.setCurrentIndex(max(0, self.kind_combo.findData(kind)))
        self._change_kind()
        if condition is not None:
            self.text_input.setText(str(condition.value))
            self.value_combo.setCurrentIndex(max(0, self.value_combo.findData(condition.value)))
            self.strength_slider.setValue(condition.score_threshold if condition.score_threshold is not None else 50)
            if condition.kind == "color":
                self.color = condition.value
                self._update_color()
            elif condition.kind in {"collection", "tag", "similar"}:
                self._picked = condition
                self.pick_button.setText(self.label_for(condition))
        self._update_strength()

    def _update_strength(self):
        value = self.strength_slider.value()
        self.strength_label.setText(f"本条件匹配强度：{value} / 100")

    def _change_kind(self):
        kind = self.kind_combo.currentData()
        self._picked = None
        self.error_label.clear()
        self.text_input.setVisible(kind in {"keyword", "semantic"})
        self.pick_button.setVisible(kind in {"color", "collection", "tag", "similar"})
        self.pick_button.setText("使用图片墙中选中的图片" if kind == "similar" else "选择")
        self.strength_box.setVisible(kind in SCORED_FILTER_KINDS)
        self.value_combo.clear()
        options = []
        if kind == "file_type":
            options = [(file_type_filter_label(v), v) for v in ["media:image", "media:video", *("ext:"+e for e in (".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"))]]
        elif kind == "orientation":
            options = [(orientation_filter_label(v), v) for v in ["landscape", "portrait", "square"]]
        elif kind == "size":
            options = [(size_filter_label(v), v) for v in ["large", "small"]]
        elif kind == "status":
            options = [("收藏", "favorite"), ("未索引", "unindexed"), ("源文件丢失", "missing"), ("文件可用", "available")]
        elif kind == "annotation":
            options = [("含有标记", "present")]
        elif kind in {"ai_scene", "ai_character"}:
            fields = dict(AI_CHARACTER_VISION_FIELD_VALUES if kind == "ai_character" else AI_VISION_FIELD_VALUES)
            if kind == "ai_scene":
                fields["lighting"] = AI_VISION_LIGHTING_VALUES
            options = [(ai_vision_label(field, value), f"{field}:{value}") for field, values in fields.items() for value in values]
        for label, value in options:
            self.value_combo.addItem(label, value)
        self.value_combo.setVisible(bool(options))
        self.help_label.setText({
            "keyword": "查找文件名、路径、备注和用户标签中的文字。", "semantic": "按画面内容匹配；需要本地语义索引。",
            "color": "匹配整张图片的颜色倾向，不指定某个物体的颜色。", "similar": "先在图片墙中选中一张已索引图片。",
            "ai_scene": "匹配已生成的 AI 场景标签；没有该标签的图片不命中。", "ai_character": "匹配已生成的 AI 角色标签；没有该标签的图片不命中。",
            "annotation": "查找在预览窗口里保存了画笔标记的图片。隐藏标记仍会命中；清空最后一笔后不再命中。",
        }.get(kind, "确定后自动更新图片墙。"))
        if kind == "color":
            self._update_color()

    def _update_color(self):
        value = QColor(*self.color)
        self.pick_button.setText("选择颜色  " + value.name().upper())

    def _pick(self):
        kind = self.kind_combo.currentData()
        if kind == "color":
            color = QColorDialog.getColor(QColor(*self.color), self, "选择画面颜色")
            if color.isValid():
                self.color = (color.red(), color.green(), color.blue())
                self._update_color()
        else:
            selected = self.pick_values(kind, self._picked)
            if selected is not None:
                self._picked = selected
                self.pick_button.setText(self.label_for(selected))

    def accept(self):
        kind = str(self.kind_combo.currentData())
        if kind in {"semantic", "keyword"}:
            value = self.text_input.text().strip()
            if not value:
                self.error_label.setText("请填写条件内容。")
                return
        elif kind == "color":
            value = self.color
        elif kind in {"collection", "tag", "similar"}:
            if self._picked is None:
                self.error_label.setText("请先选择条件内容。")
                return
            value = self._picked.value
        else:
            value = self.value_combo.currentData()
            if value is None:
                return
            if kind.startswith("ai_"):
                kind = "ai_vision"
        self.result_filter = SearchFilter(kind, value, self.strength_slider.value() if kind in SCORED_FILTER_KINDS else None)
        super().accept()


class FilterPanel(QWidget):
    quickChanged = Signal()
    draftChanged = Signal()
    applyRequested = Signal(object)
    scopeRequested = Signal()
    undoRequested = Signal()
    inspectExcludedRequested = Signal()
    strengthChanged = Signal(object)
    strengthFinished = Signal()

    def __init__(self, *, label_for: Callable, pick_values: Callable, parent=None):
        super().__init__(parent)
        self.label_for = label_for
        self.pick_values = pick_values
        self.draft = FilterPlan()
        self.applied = FilterPlan()
        self._busy = False
        self._live_available = False
        self.reference_mode = False
        self._quick_modes = {False: {}, True: {"include": "semantic", "exclude": "semantic"}}
        self.clear_context_on_apply = False
        self.error = ""
        self.strength_sliders: dict[tuple[str, int, int], QSlider] = {}
        self.section_boxes: dict[str, QWidget] = {}
        self.section_headers: dict[str, WrappingLayout] = {}
        self.section_scrolls: dict[str, QScrollArea] = {}
        self.section_layouts: dict[str, QVBoxLayout] = {}
        self.section_footers: dict[str, QWidget] = {}
        self.condition_rows: dict[tuple[str, int, int], QWidget] = {}
        self._context_actions = []
        set_theme_style(self, """
            FilterPanel QPushButton { padding: 3px 7px; min-height: 20px; }
            FilterPanel QComboBox { padding: 3px 20px 3px 6px; min-height: 20px; }
            FilterPanel QPushButton#filterGroupMatch { text-align: left; padding-right: 19px; }
            QPushButton#filterGroupMatch::menu-indicator {
                subcontrol-origin: padding; subcontrol-position: center right; right: 5px;
            }
            QWidget#includeFilterBox, QWidget#excludeFilterBox {
                background: @raised@; border: 1px solid @border@; border-radius: 8px;
            }
            QWidget#filterSectionHeader, QWidget#filterSectionContent { background: transparent; }
            QWidget#filterGroupFooter { background: transparent; border-top: 1px solid @border@; }
            QWidget#includeFilterBox QLabel, QWidget#excludeFilterBox QLabel { background: transparent; }
            QWidget#filterCondition { background: transparent; border: none; border-radius: 4px; }
            QWidget#filterCondition QPushButton { border: none; background: transparent; padding: 2px 3px; }
            QWidget#filterCondition QPushButton:hover { background: @hover@; }
            QPushButton#filterConditionName { text-align: left; }
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self.scope_bar = QWidget()
        self.scope_row = QHBoxLayout(self.scope_bar)
        self.scope_row.setContentsMargins(0, 0, 0, 0)
        self.scope_row.setSpacing(6)
        self.scope_row.addWidget(QLabel("范围"))
        self.scope_button = QPushButton("全部图库 ▾")
        self.scope_button.setMinimumWidth(100)
        self.scope_button.setMaximumWidth(280)
        self.scope_button.clicked.connect(self.scopeRequested)
        self.scope_row.addWidget(self.scope_button)
        self.scope_limits = QLabel()
        self.scope_limits.setProperty("role", "muted")
        self.scope_limits.hide()
        self.scope_row.addWidget(self.scope_limits)
        self.scope_row.addStretch(1)
        outer.addWidget(self.scope_bar)

        self.quick_fields = {}
        columns = QHBoxLayout()
        columns.setSpacing(10)
        columns.setAlignment(Qt.AlignmentFlag.AlignTop)
        for section, title in (("include", "保留"), ("exclude", "排除")):
            box = QWidget()
            box.setObjectName(section + "FilterBox")
            box.setAccessibleName(title + "条件区域")
            box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            box.setMinimumWidth(0)
            layout = QVBoxLayout(box)
            layout.setContentsMargins(8, 7, 8, 7)
            layout.setSpacing(5)

            line = QHBoxLayout()
            line.setSpacing(6)
            title_label = QLabel(title)
            title_label.setProperty("role", "filterExclude" if section == "exclude" else "filterInclude")
            title_label.setToolTip("从结果中移除符合条件的图片" if section == "exclude" else "留下符合条件的图片")
            line.addWidget(title_label)
            mode = QComboBox()
            mode.setAccessibleName(title + "搜索方式")
            mode.addItem("文件名", "filename")
            mode.addItem("语义", "semantic")
            mode.setToolTip("文件名仅匹配名称；语义按已索引的画面内容匹配。")
            field = QLineEdit()
            field.setAccessibleName(title + "搜索")
            field.setPlaceholderText("输入搜索词，按回车")
            field.setMinimumWidth(48)
            field.setClearButtonEnabled(True)
            field.textChanged.connect(lambda _text, side=section: self._quick_edited(side))
            mode.currentIndexChanged.connect(lambda _index, side=section: self._quick_edited(side))
            field.returnPressed.connect(self._apply_draft)
            line.addWidget(field, 1)
            line.addWidget(mode)
            layout.addLayout(line)
            self.quick_fields[section] = (field, mode)

            header = QWidget()
            header.setObjectName("filterSectionHeader")
            header_layout = WrappingLayout(header, spacing=5)
            layout.addWidget(header)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setStyleSheet("QScrollArea { border: 0; background: transparent; }")
            scroll.viewport().setStyleSheet("background: transparent;")
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QWidget()
            content.setObjectName("filterSectionContent")
            rows = QVBoxLayout(content)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(4)
            rows.setAlignment(Qt.AlignmentFlag.AlignTop)
            scroll.setWidget(content)
            layout.addWidget(scroll)

            footer = QWidget()
            footer.setObjectName("filterGroupFooter")
            footer_row = QHBoxLayout(footer)
            footer_row.setContentsMargins(0, 5, 0, 0)
            footer_row.addStretch(1)
            add_group = QPushButton(f"新建{title}组")
            add_group.setToolTip("添加一组独立的排除条件" if section == "exclude" else "添加一组独立的保留条件")
            add_group.clicked.connect(lambda checked=False, side=section: self.add_group(side))
            footer_row.addWidget(add_group)
            layout.addWidget(footer)
            columns.addWidget(box, 1, Qt.AlignmentFlag.AlignTop)
            self.section_boxes[section] = box
            self.section_headers[section] = header_layout
            self.section_scrolls[section] = scroll
            self.section_layouts[section] = rows
            self.section_footers[section] = footer
        outer.addLayout(columns)
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self._reflow_conditions)

        self.result_row = QHBoxLayout()
        self.result_row.setSpacing(6)
        self.result_label = QLabel()
        self.result_label.setMinimumWidth(110)
        self.result_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.result_row.addWidget(self.result_label, 1)
        self.context_button = QPushButton("范围限制")
        self.context_button.clicked.connect(self._show_context_actions)
        self.context_button.hide()
        self.result_row.addWidget(self.context_button)
        self.inspect_button = QPushButton("查看排除项")
        self.inspect_button.clicked.connect(self.inspectExcludedRequested)
        self.inspect_button.hide()
        self.result_row.addWidget(self.inspect_button)
        self.status_label = QLabel()
        self.status_label.setMaximumWidth(175)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.result_row.addWidget(self.status_label)
        self.undo_button = QPushButton("撤销")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undoRequested)
        self.result_row.addWidget(self.undo_button)
        self.clear_button = QPushButton("清除")
        self.clear_button.setToolTip("清除筛选条件，应用后恢复基础范围")
        self.clear_button.clicked.connect(self.clear_draft)
        self.result_row.addWidget(self.clear_button)
        self.apply_button = QPushButton("应用筛选")
        self.apply_button.setObjectName("filterApplyButton")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.clicked.connect(self._apply_draft)
        self.result_row.addWidget(self.apply_button)
        outer.addLayout(self.result_row)
        self._render()

    def _apply_draft(self):
        if self._busy:
            return
        self.strengthFinished.emit()
        self.applyRequested.emit(self.draft)

    def _quick_edited(self, section):
        field, mode = self.quick_fields[section]
        text = field.text().strip()
        kind = mode.currentData()
        self._quick_modes[self.reference_mode][section] = kind
        old = getattr(self.draft, "quick_" + section)
        condition = (old if old and old.kind == kind and old.value == text
                     else SearchFilter(kind, text, 50 if kind == "semantic" else None) if text else None)
        self.draft = replace(self.draft, **{"quick_" + section: condition})
        self._update_status()
        self.quickChanged.emit()

    def set_reference_mode(self, active):
        if active == self.reference_mode:
            return
        self.reference_mode = active
        self.scope_bar.setVisible(not active)
        self.context_button.setVisible(not active and bool(self._context_actions))
        self.clear_button.setText('清除细筛' if active else '清除')
        self.clear_button.setToolTip('清除所有保留和排除条件，恢复节点候选图' if active else '清除后自动更新图片墙')
        for field, _ in self.quick_fields.values():
            field.setPlaceholderText('在结果中搜索，按回车' if active else '输入搜索词，按回车')
            field.setToolTip('只筛选本次节点关键词搜到的候选图。' if active else '')
        self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_timer.start(0)

    def _reflow_conditions(self):
        # Each box fits its own rows. Only unusually long rule lists scroll,
        # keeping at least five conditions visible even in a short window.
        maximum = max(166, min(360, int(self.window().height() * .35) - 48))
        for section, layout in self.section_layouts.items():
            layout.invalidate()
            box = self.section_boxes[section]
            margins = box.layout().contentsMargins()
            width = max(1, box.width() - margins.left() - margins.right())
            height = layout.heightForWidth(width) if layout.hasHeightForWidth() else layout.sizeHint().height()
            scroll = self.section_scrolls[section]
            scroll.setFixedHeight(min(maximum, max(0, height)))
            scroll.setVisible(height > 0)

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()

    def set_plan(self, plan: FilterPlan, *, force=False):
        if force or plan != self.applied:
            self.applied = plan
            self.draft = plan
            self.clear_context_on_apply = False
            self.error = ""
            self._render()

    def accept_live_plan(self, plan):
        # Never rebuild widgets under an active mouse drag.
        self.applied = plan
        self._update_status()

    def set_live_available(self, available):
        self._live_available = available
        self._update_status()

    def set_busy(self, busy: bool):
        self._busy = busy
        self.apply_button.setEnabled(not busy)
        self.scope_button.setEnabled(not busy)
        for slider in self.strength_sliders.values():
            slider.setEnabled(not busy)
        self._update_status()

    def _update_status(self):
        dirty = self.draft != self.applied or self.clear_context_on_apply
        live = self._live_available and same_filter_criteria(self.applied, self.draft) and not self.clear_context_on_apply
        text = ("正在筛选…" if self._busy else self.error or
                ("实时调整中…" if dirty and live else "修改未应用" if dirty else "拖动滑块即更新" if self.strength_sliders and self._live_available else
                 "条件已应用" if self.applied.has_conditions else "添加条件开始筛选"))
        self.status_label.setText(text)
        self.status_label.setToolTip(text)
        self.clear_button.setVisible(not self.reference_mode or self.draft.has_refinements or self.applied.has_refinements)
        for (section, _, _), slider in self.strength_sliders.items():
            effect = "宽松：排除更多图片；严格：排除更少图片。" if section == "exclude" else "宽松：保留更多图片；严格：保留更少图片。"
            slider.setToolTip(effect + ("拖动立即更新图片墙，无需应用。" if live else "条件会自动更新；完成后可拖动实时调整。") + "\n数值是相对匹配强度，不是识别概率。")

    def clear_draft(self):
        self.strengthFinished.emit()
        self.draft = FilterPlan(reference=self.draft.reference) if self.reference_mode else FilterPlan()
        self.clear_context_on_apply = not self.reference_mode
        self.error = ""
        self._render()
        self.draftChanged.emit()

    def set_context_actions(self, actions):
        self._context_actions = actions
        self.context_button.setText(f"范围限制 · {len(actions)}")
        self.context_button.setToolTip("\n".join(label for label, _ in actions))
        self.context_button.setVisible(not self.reference_mode and bool(actions))

    def set_inspect_count(self, count):
        self.inspect_button.setText(f'查看排除 · {count}')
        self.inspect_button.setVisible(bool(count))

    def _show_context_actions(self):
        menu = QMenu(self.context_button)
        for label, callback in self._context_actions:
            menu.addAction(label, callback)
        menu.exec(self.context_button.mapToGlobal(self.context_button.rect().bottomLeft()))

    def _render_quick_fields(self):
        for section, (field, mode) in self.quick_fields.items():
            condition = getattr(self.draft, "quick_" + section)
            value = str(condition.value) if condition else ""
            if field.text().strip() != value:
                blocked = field.blockSignals(True)
                field.setText(value)
                field.blockSignals(blocked)
            kind = condition.kind if condition else self._quick_modes[self.reference_mode].get(section, 'filename')
            if mode.currentData() != kind:
                blocked = mode.blockSignals(True)
                mode.setCurrentIndex(mode.findData(kind))
                mode.blockSignals(blocked)

    def _render(self):
        self._render_quick_fields()
        self.strength_sliders.clear()
        self.condition_rows.clear()
        for section in ("include", "exclude"):
            self._clear_layout(self.section_headers[section])
            self._clear_layout(self.section_layouts[section])
            groups = self._groups(section)
            show_groups = any(group.filters for group in groups)
            self.section_footers[section].setVisible(show_groups)
            for index, group in enumerate(groups):
                self._render_group(section, index, group, show_groups=show_groups)
        self._reflow_conditions()
        self._layout_timer.start(0)
        self._update_status()

    def _render_group(self, section, index, group, *, show_groups):
        rows = self.section_layouts[section]
        if index == 0:
            header = self.section_headers[section]
        else:
            header_widget = QWidget()
            header_widget.setObjectName("filterSectionHeader")
            header = WrappingLayout(header_widget, spacing=5)
            rows.addWidget(header_widget)
        title = "保留" if section == "include" else "排除"
        if show_groups:
            caption = QLabel(f"第 {index + 1} 组")
            caption.setProperty("role", "muted")
            header.addWidget(caption)
        group_title = f"{title}第 {index + 1} 组" if show_groups else title + "组"
        if group.filters:
            header.addWidget(self._match_mode_button(section, index, group, group_title))
        add = QPushButton("添加筛选项…")
        add.setAccessibleName(f"{group_title}：添加筛选项" if show_groups else f"{title}：添加筛选项")
        add.clicked.connect(lambda checked=False, s=section, i=index: self.edit_condition(s, i))
        header.addWidget(add)
        if show_groups:
            remove = QPushButton("×")
            remove.setFixedWidth(22)
            remove.setAccessibleName("删除" + group_title)
            remove.setToolTip("删除本组条件")
            remove.clicked.connect(lambda checked=False, s=section, i=index: self.remove_group(s, i))
            header.addWidget(remove)
        for ci, condition in enumerate(group.filters):
            self._render_condition(rows, section, index, ci, condition, group_title)

    def _match_mode_button(self, section, index, group, group_title):
        mode = QPushButton("任一满足" if group.match_mode == "any" else "全部满足")
        mode.setObjectName("filterGroupMatch")
        mode.setAccessibleName(group_title + "匹配方式")
        mode.setToolTip("全部：同时满足本组所有条件。任一：满足其中一个就命中。不同组的命中图片会合并。")
        mode_menu = QMenu(mode)
        choices = QActionGroup(mode_menu)
        for value, label in (("all", "全部满足"), ("any", "任一满足")):
            action = mode_menu.addAction(label)
            choices.addAction(action)
            action.setCheckable(True)
            action.setChecked(group.match_mode == value)
            action.triggered.connect(lambda checked=False, s=section, i=index, m=value: self.set_group_mode(s, i, m))
        mode.setMenu(mode_menu)
        return mode

    def _render_condition(self, rows, section, index, ci, condition, group_title):
        row_widget = QWidget()
        row_widget.setObjectName("filterCondition")
        row_widget.setFixedHeight(30)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(4, 0, 2, 0)
        row_layout.setSpacing(4)
        if condition.kind == "color":
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(f"background: {QColor(*condition.value).name()}; border-radius: 2px;")
            row_layout.addWidget(swatch)
        text = self.label_for(condition)
        edit = ConditionNameButton(text)
        edit.setObjectName("filterConditionName")
        edit.setMinimumWidth(24)
        edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        edit.setToolTip(text + "\n点击编辑此条件")
        edit.clicked.connect(lambda checked=False, s=section, i=index, c=ci: self.edit_condition(s, i, c))
        row_layout.addWidget(edit, 3)
        if condition.kind in SCORED_FILTER_KINDS:
            row_layout.addWidget(QLabel("宽松"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setMinimumWidth(80)
            slider.setMaximumWidth(220)
            slider.setValue(condition.score_threshold or 0)
            slider.setAccessibleName(f"{group_title} · {text} · 匹配强度")
            slider.setProperty("filterSection", section)
            self.strength_sliders[section, index, ci] = slider
            row_layout.addWidget(slider, 2)
            row_layout.addWidget(QLabel("严格"))
            number = QLabel(str(slider.value()))
            number.setFixedWidth(24)
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_layout.addWidget(number)
            slider.valueChanged.connect(lambda value, label=number: label.setText(str(value)))
            slider.valueChanged.connect(lambda value, s=section, i=index, c=ci: self._change_strength(s, i, c, value))
            slider.sliderReleased.connect(self.strengthFinished)
            slider.setEnabled(not self._busy)
        close = QPushButton("×")
        close.setFixedWidth(20)
        close.setAccessibleName("移除" + text)
        close.clicked.connect(lambda checked=False, s=section, i=index, c=ci: self.remove_condition(s, i, c))
        row_layout.addWidget(close)
        self.condition_rows[section, index, ci] = row_widget
        rows.addWidget(row_widget)

    def _change_strength(self, section, index, condition_index, value):
        groups = self._groups(section)
        filters = list(groups[index].filters)
        filters[condition_index] = replace(filters[condition_index], score_threshold=value)
        groups[index] = replace(groups[index], filters=tuple(filters))
        self.draft = replace(self.draft, **{section: tuple(groups)})
        self._update_status()
        self.strengthChanged.emit(self.draft)

    def _groups(self, section):
        groups = list(getattr(self.draft, section))
        return groups if any(group.filters for group in groups) else groups[:1] or [FilterGroup()]

    def _set_groups(self, section, groups):
        self.strengthFinished.emit()
        self.draft = replace(self.draft, **{section: tuple(groups)})
        self.error = ""
        self._render()
        self.draftChanged.emit()

    def add_group(self, section):
        groups = self._groups(section)
        if not any(group.filters for group in groups):
            return
        groups.append(FilterGroup())
        self._set_groups(section, groups)
        scroll = self.section_scrolls[section]
        bar = scroll.verticalScrollBar()
        QTimer.singleShot(0, scroll, lambda: bar.setValue(bar.maximum()))

    def remove_group(self, section, index):
        groups = self._groups(section)
        groups.pop(index)
        self._set_groups(section, groups)

    def set_group_mode(self, section, index, mode):
        groups = self._groups(section)
        if groups[index].match_mode == mode:
            return
        groups[index] = replace(groups[index], match_mode=mode)
        self._set_groups(section, groups)

    def remove_condition(self, section, index, condition_index):
        groups = self._groups(section)
        conditions = list(groups[index].filters)
        conditions.pop(condition_index)
        groups[index] = replace(groups[index], filters=tuple(conditions))
        self._set_groups(section, groups)

    def edit_condition(self, section, index, condition_index=None):
        self.strengthFinished.emit()
        groups = self._groups(section)
        condition = groups[index].filters[condition_index] if condition_index is not None else None
        dialog = FilterEditorDialog(condition=condition, label_for=self.label_for, pick_values=self.pick_values, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_filter is None:
            return
        self.put_condition(section, index, dialog.result_filter, condition_index)

    def put_condition(self, section, index, condition, condition_index=None):
        groups = self._groups(section)
        conditions = list(groups[index].filters)
        if condition_index is None:
            conditions.append(condition)
        else:
            conditions[condition_index] = condition
        groups[index] = replace(groups[index], filters=tuple(conditions))
        self._set_groups(section, groups)
