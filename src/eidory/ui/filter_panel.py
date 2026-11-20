from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from eidory.ui.theme_colors import set_theme_style
from PySide6.QtWidgets import (
    QApplication, QBoxLayout, QButtonGroup, QColorDialog, QComboBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QPushButton,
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

QUICK_SEARCH_PLACEHOLDER = "输入画面内容，按回车添加并搜索"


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

    def setFullText(self, text):
        if self.full_text != text:
            self.full_text = text
            self.setText(self.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, self.width() - 10)))
            self.updateGeometry()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.fontMetrics().elidedText(self.full_text, Qt.TextElideMode.ElideRight, max(0, self.width() - 10)))


class FilterConditionEditor(QWidget):
    confirmed = Signal()
    cancelled = Signal()

    def __init__(self, *, condition: SearchFilter | None, label_for: Callable,
                 pick_values: Callable, parent=None):
        super().__init__(parent)
        self.setObjectName("filterConditionEditor")
        self.label_for = label_for
        self.pick_values = pick_values
        self._editing_legacy_favorite = condition == SearchFilter("status", "favorite")
        self._picked: SearchFilter | None = None
        self.color = (255, 0, 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 5, 0, 0)
        layout.setSpacing(4)
        form = QFormLayout()
        self.kind_combo = QComboBox()
        self.kind_combo.setAccessibleName("条件类型")
        for label, kind in [
            ("画面内容（语义）", "semantic"), ("文字信息（关键词）", "keyword"), ("文件名", "filename"),
            ("画面颜色", "color"), ("相似图", "similar"), ("文件夹", "collection"),
            ("用户标签", "tag"), ("文件类型", "file_type"), ("方向", "orientation"),
            ("尺寸", "size"), ("状态", "status"), ("标记", "annotation"), ("AI 场景标签", "ai_scene"),
            ("AI 角色标签", "ai_character"),
        ]:
            self.kind_combo.addItem(label, kind)
        form.addRow(self.kind_combo)
        self.text_input = QLineEdit()
        self.text_input.setMaxLength(500)
        self.text_input.setPlaceholderText("例如：飞机")
        form.addRow(self.text_input)
        self.value_combo = QComboBox()
        form.addRow(self.value_combo)
        self.pick_button = QPushButton("选择")
        form.addRow(self.pick_button)
        self.strength_box = QWidget()
        strength_row = QHBoxLayout(self.strength_box)
        strength_row.setContentsMargins(0, 0, 0, 0)
        self.strength_label = QLabel()
        self.strength_label.setMinimumWidth(self.strength_label.fontMetrics().horizontalAdvance("匹配强度 100"))
        strength_row.addWidget(self.strength_label)
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setValue(50)
        self.strength_slider.setAccessibleName("当前条件匹配强度")
        strength_row.addWidget(self.strength_slider, 1)
        self.strength_box.setToolTip("每项独立筛选。语义关联过弱的图片在宽松模式下也可能没有匹配。")
        form.addRow(self.strength_box)
        layout.addLayout(form)
        self.help_label = QLabel()
        self.help_label.setWordWrap(True)
        layout.addWidget(self.help_label)
        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setProperty("role", "warning")
        self.error_label.hide()
        layout.addWidget(self.error_label)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.cancelled)
        buttons.addWidget(cancel)
        self.confirm_button = QPushButton("确定条件" if condition else "添加条件")
        self.confirm_button.clicked.connect(self.confirmed)
        buttons.addWidget(self.confirm_button)
        layout.addLayout(buttons)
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
        self.setFocusProxy(self.text_input if self.kind_combo.currentData() in {"semantic", "keyword", "filename"} else self.kind_combo)

    def _update_strength(self):
        value = self.strength_slider.value()
        self.strength_label.setText(f"匹配强度 {value}")

    def _change_kind(self):
        kind = self.kind_combo.currentData()
        self._picked = None
        self.error_label.clear()
        self.error_label.hide()
        self.text_input.setVisible(kind in {"keyword", "semantic", "filename"})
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
            options = [("未索引", "unindexed"), ("源文件丢失", "missing"), ("文件可用", "available")]
            if self._editing_legacy_favorite:
                options.insert(0, ("旧收藏", "favorite"))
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
            "keyword": "查找文件名、路径、备注和用户标签中的文字。", "filename": "匹配文件名中包含的文字。",
            "semantic": "按图像与文字的相似程度筛选。人物数量等细节可能判断有误。",
            "color": "匹配整张图片的颜色倾向，不指定某个物体的颜色。", "similar": "使用图片墙中选中的图片作为参考。",
            "ai_scene": "匹配已生成的 AI 场景标签；没有该标签的图片不命中。", "ai_character": "匹配已生成的 AI 角色标签；没有该标签的图片不命中。",
            "annotation": "查找在预览窗口里保存了画笔标记的图片。隐藏标记仍会命中；清空最后一笔后不再命中。",
        }.get(kind, ""))
        self.help_label.setVisible(bool(self.help_label.text()))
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

    def condition(self) -> SearchFilter | None:
        kind = str(self.kind_combo.currentData())
        if kind in {"semantic", "keyword", "filename"}:
            value = self.text_input.text().strip()
            if not value:
                self.error_label.setText("请填写条件内容。")
                self.error_label.show()
                self.text_input.setFocus()
                return
        elif kind == "color":
            value = self.color
        elif kind in {"collection", "tag", "similar"}:
            if self._picked is None:
                self.error_label.setText("请先选择条件内容。")
                self.error_label.show()
                self.pick_button.setFocus()
                return
            value = self._picked.value
        else:
            value = self.value_combo.currentData()
            if value is None:
                return
            if kind.startswith("ai_"):
                kind = "ai_vision"
        return SearchFilter(kind, value, self.strength_slider.value() if kind in SCORED_FILTER_KINDS else None)

    def has_empty_text(self):
        return self.kind_combo.currentData() in {"semantic", "keyword", "filename"} and not self.text_input.text().strip()


class FilterPanel(QWidget):
    quickChanged = Signal()
    draftChanged = Signal()
    applyRequested = Signal(object)
    matchModeChanged = Signal(object)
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
        self.clear_context_on_apply = False
        self.error = ""
        self.strength_sliders: dict[tuple[str, int, int], QSlider] = {}
        self.section_boxes: dict[str, QWidget] = {}
        self.section_buttons: dict[str, QPushButton] = {}
        self.section_toggles: dict[str, QPushButton] = {}
        self.section_details: dict[str, QWidget] = {}
        self.section_scrolls: dict[str, QScrollArea] = {}
        self.section_layouts: dict[str, QVBoxLayout] = {}
        self.section_footers: dict[str, QWidget] = {}
        self.condition_rows: dict[tuple[str, int, int], QWidget] = {}
        self.condition_count_labels: dict[tuple[str, int, int], QLabel] = {}
        self._match_counts: dict[SearchFilter, int] = {}
        self._match_count_digits = 1
        self.group_mode_buttons: dict[tuple[str, int, str], QPushButton] = {}
        self.active_groups = {"include": 0, "exclude": 0}
        self.group_selectors: dict[tuple[str, int], QPushButton] = {}
        self._editing_sections: set[str] = set()
        self._preview_section: str | None = None
        self.condition_editors: dict[str, tuple[FilterConditionEditor, int, int | None]] = {}
        set_theme_style(self, """
            FilterPanel QPushButton { padding: 3px 7px; min-height: 20px; }
            FilterPanel QComboBox { padding: 3px 20px 3px 6px; min-height: 20px; }
            FilterPanel QPushButton#filterGroupMatch:checked, FilterPanel QPushButton#filterGroupSelect:checked {
                background: @selection@; border: 1px solid @link@; color: @selection_text@;
            }
            QLabel#filterPendingStatus { color: @warning@; }
            QWidget#includeFilterBox, QWidget#excludeFilterBox {
                background: @raised@; border: 1px solid @border@; border-radius: 8px;
            }
            QWidget#filterSectionHeader, QWidget#filterSectionContent { background: transparent; }
            QWidget#filterGroupFooter { background: transparent; border-top: 1px solid @border@; }
            QWidget#includeFilterBox QLabel, QWidget#excludeFilterBox QLabel { background: transparent; }
            QWidget#filterCondition, QWidget#filterConditionEditor { background: transparent; border: none; border-radius: 4px; }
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
        self.scope_button = QPushButton("搜索范围：全部图库 ▾")
        self.scope_button.setAccessibleName("搜索范围")
        self.scope_button.setMinimumWidth(100)
        self.scope_button.setMaximumWidth(280)
        self.scope_button.clicked.connect(self.scopeRequested)
        self.scope_row.addWidget(self.scope_button)
        self.scope_row.addStretch(1)
        outer.addWidget(self.scope_bar)

        self.quick_fields: dict[str, QLineEdit] = {}
        self.quick_strength_sliders: dict[str, QSlider] = {}
        self.quick_strength_values: dict[str, QLabel] = {}
        self._quick_strength_rows: dict[str, tuple[QHBoxLayout, QHBoxLayout, QWidget]] = {}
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
            field = QLineEdit()
            field.setAccessibleName(title + "搜索")
            field.setPlaceholderText(QUICK_SEARCH_PLACEHOLDER)
            field.setMinimumWidth(48)
            field.setMaxLength(500)
            field.setClearButtonEnabled(True)
            field.textChanged.connect(lambda _text, side=section: self._quick_edited(side))
            field.returnPressed.connect(self._apply_draft)
            line.addWidget(field, 1)

            strength = QWidget()
            strength_row = QHBoxLayout(strength)
            strength_row.setContentsMargins(0, 0, 0, 0)
            strength_row.setSpacing(4)
            strength_row.addWidget(QLabel("宽松"))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(50)
            slider.setMinimumWidth(55)
            slider.setMaximumWidth(120)
            slider.setAccessibleName(title + "语义匹配强度")
            effect = "宽松排除更多，严格排除更少。" if section == "exclude" else "宽松保留更多，严格保留更少。"
            slider.setToolTip(effect + "\n设置正在输入的条件，按回车添加并搜索。")
            strength_row.addWidget(slider, 1)
            strength_row.addWidget(QLabel("严格"))
            number = QLabel(str(slider.value()))
            number.setMinimumWidth(number.fontMetrics().horizontalAdvance("100"))
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            strength_row.addWidget(number)
            slider.valueChanged.connect(lambda value, label=number: label.setText(str(value)))
            self.quick_strength_sliders[section] = slider
            self.quick_strength_values[section] = number
            line.addWidget(strength)
            layout.addLayout(line)
            self.quick_fields[section] = field

            add = QPushButton("添加筛选项…")
            add.setAccessibleName(f"{title}：添加筛选项")
            add.clicked.connect(lambda _checked=False, side=section: self.edit_condition(side, self.active_groups[side]))
            details = ConditionNameButton("▾")
            details.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            details.clicked.connect(lambda _checked=False, side=section: self.toggle_conditions(side))
            buttons = QWidget()
            buttons.setObjectName("filterSectionHeader")
            buttons_layout = QHBoxLayout(buttons)
            buttons_layout.setContentsMargins(0, 0, 0, 0)
            buttons_layout.setSpacing(5)
            buttons_layout.addWidget(add)
            buttons_layout.addWidget(details)
            details_row = QHBoxLayout()
            details_row.setSpacing(6)
            details_row.addWidget(buttons)
            buttons_layout.addStretch()
            layout.addLayout(details_row)
            self._quick_strength_rows[section] = (line, details_row, strength)
            columns.addWidget(box, 1, Qt.AlignmentFlag.AlignTop)

            section_details = QWidget()
            section_details.setObjectName("filterSectionContent")
            detail_layout = QVBoxLayout(section_details)
            detail_layout.setContentsMargins(0, 0, 0, 0)
            detail_layout.setSpacing(5)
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
            detail_layout.addWidget(scroll)

            footer = QWidget()
            footer.setObjectName("filterGroupFooter")
            footer_row = QHBoxLayout(footer)
            footer_row.setContentsMargins(0, 5, 0, 0)
            footer_row.addStretch(1)
            add_group = QPushButton(f"新建{title}组")
            add_group.setToolTip("添加一组独立的排除条件" if section == "exclude" else "添加一组独立的保留条件")
            add_group.clicked.connect(lambda checked=False, side=section: self.add_group(side))
            footer_row.addWidget(add_group)
            detail_layout.addWidget(footer)
            layout.addWidget(section_details)
            self.section_boxes[section] = box
            self.section_buttons[section] = add
            self.section_toggles[section] = details
            self.section_details[section] = section_details
            self.section_scrolls[section] = scroll
            self.section_layouts[section] = rows
            self.section_footers[section] = footer
        outer.addLayout(columns)
        self.result_row = QHBoxLayout()
        self.result_row.setSpacing(6)
        self.result_label = QLabel()
        self.result_label.setMinimumWidth(110)
        self.result_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.result_row.addWidget(self.result_label, 1)
        self.inspect_button = QPushButton("查看排除项")
        self.inspect_button.clicked.connect(self.inspectExcludedRequested)
        self.inspect_button.hide()
        self.result_row.addWidget(self.inspect_button)
        self.status_label = QLabel()
        self.status_label.setObjectName("filterPendingStatus")
        self.status_label.setMaximumWidth(175)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.result_row.addWidget(self.status_label)
        self.undo_button = QPushButton("撤销")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undoRequested)
        self.result_row.addWidget(self.undo_button)
        self.clear_button = QPushButton("清除")
        self.clear_button.setToolTip("清除筛选条件，应用后恢复基础范围")
        self.clear_button.clicked.connect(self._clear_and_apply)
        self.result_row.addWidget(self.clear_button)
        self.apply_button = QPushButton("应用筛选")
        self.apply_button.setObjectName("filterApplyButton")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.clicked.connect(self._apply_draft)
        self.result_row.addWidget(self.apply_button)
        outer.addLayout(self.result_row)
        self._render()

    def _apply_draft(self, *, submitting_editor=None):
        if self._busy:
            return
        self.strengthFinished.emit()
        conditions = {}
        for section, (editor, _, index) in self.condition_editors.items():
            if section != submitting_editor and index is None and editor.has_empty_text():
                continue
            condition = editor.condition()
            if condition is None:
                self._editing_sections.add(section)
                self._show_section_details(section)
                editor.setFocus()
                return
            conditions[section] = condition
        for section in tuple(self.condition_editors):
            if condition := conditions.get(section):
                self._commit_editor(section, condition)
            else:
                self._discard_editor(section)
        self.draft = self.plan_with_quick_entries()
        self._clear_quick_entries()
        self.collapse_conditions()
        self.applyRequested.emit(self.draft)

    def plan_with_quick_entries(self):
        plan = self.draft
        for section, field in self.quick_fields.items():
            text = field.text().strip()
            if not text:
                continue
            groups = self._groups(section)
            index = self.active_groups[section]
            condition = SearchFilter("semantic", text, self.quick_strength_sliders[section].value())
            group = groups[index]
            if condition not in group.filters:
                groups[index] = replace(group, filters=(*group.filters, condition))
            plan = replace(plan, **{section: tuple(groups)})
        return plan

    def _clear_quick_entries(self):
        for section, field in self.quick_fields.items():
            with QSignalBlocker(field):
                field.clear()
            self.quick_strength_sliders[section].setValue(50)
            self._quick_strength_rows[section][2].hide()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._apply_draft()
            event.accept()
        elif event.key() == Qt.Key.Key_Escape and self._preview_section is not None:
            self._close_conditions_preview()
            event.accept()
        else:
            super().keyPressEvent(event)

    def _quick_edited(self, section):
        field = self.quick_fields[section]
        controls = self._quick_strength_rows[section][2]
        controls.setVisible(bool(field.text().strip()))
        self._fit_quick_strength()
        self._update_status()
        self.quickChanged.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_quick_strength()
        for section in self.section_details:
            self._size_conditions(section)

    def _fit_quick_strength(self):
        for section, (line, lower, controls) in self._quick_strength_rows.items():
            if controls.isHidden():
                continue
            margins = self.section_boxes[section].layout().contentsMargins()
            available = (self.width() - 10) // 2 - margins.left() - margins.right()
            title = line.itemAt(0).widget()
            field = self.quick_fields[section]
            text_width = field.fontMetrics().horizontalAdvance(field.placeholderText()) + 20
            needed = title.sizeHint().width() + text_width + controls.sizeHint().width() + 2 * line.spacing()
            inline = available >= needed
            if inline:
                if line.indexOf(controls) < 0:
                    lower.removeWidget(controls)
                    line.insertWidget(2, controls)
            elif line.indexOf(controls) >= 0:
                line.removeWidget(controls)
                lower.addWidget(controls, alignment=Qt.AlignmentFlag.AlignLeft)
            buttons = lower.itemAt(0).widget()
            fits_below = buttons.sizeHint().width() + lower.spacing() + controls.sizeHint().width() <= available
            direction = QBoxLayout.Direction.LeftToRight if inline or fits_below else QBoxLayout.Direction.TopToBottom
            if lower.direction() != direction:
                lower.setDirection(direction)

    def set_reference_mode(self, active):
        if active == self.reference_mode:
            return
        self.reference_mode = active
        self.scope_bar.setVisible(not active)
        self.clear_button.setText('清除细筛' if active else '清除')
        self.clear_button.setToolTip('清除所有保留和排除条件，恢复首轮关键词结果' if active else '清除后自动更新图片墙')
        self._render()

    def hideEvent(self, event):
        self._close_conditions_preview()
        super().hideEvent(event)

    def toggle_conditions(self, section):
        opening = self.section_details[section].isHidden()
        self._close_conditions_preview()
        self._editing_sections.discard(section)
        if opening:
            self._preview_section = section
            QApplication.instance().installEventFilter(self)
        self._show_section_details(section)

    def _close_conditions_preview(self):
        section = self._preview_section
        if section is not None:
            self._preview_section = None
            QApplication.instance().removeEventFilter(self)
            self._show_section_details(section)

    def eventFilter(self, watched, event):
        if self._preview_section is not None:
            box = self.section_boxes[self._preview_section]
            if event.type() == QEvent.Type.MouseButtonRelease and isinstance(watched, QWidget):
                if watched is not box and not box.isAncestorOf(watched):
                    section = self._preview_section
                    QTimer.singleShot(0, self, lambda: self._close_conditions_preview()
                                      if self._preview_section == section else None)
            elif event.type() == QEvent.Type.ApplicationDeactivate:
                self._close_conditions_preview()
        return super().eventFilter(watched, event)

    def collapse_conditions(self):
        self._close_conditions_preview()
        self._editing_sections.clear()
        for section in self.section_details:
            self._show_section_details(section)

    def _show_section_details(self, section):
        expanded = section in self._editing_sections or section == self._preview_section
        self.section_details[section].setVisible(expanded)
        groups = [group for group in self._groups(section) if group.filters]
        count = sum(len(group.filters) for group in groups)
        expressions = []
        for group in groups:
            names = [str(f.value) if f.kind == "semantic" else self.label_for(f) for f in group.filters]
            expression = (" 且 " if group.match_mode == "all" else " 或 ").join(names)
            expressions.append(f"（{expression}）" if len(groups) > 1 and len(names) > 1 else expression)
        summary = " 或 ".join(expressions)
        arrow = self.section_toggles[section]
        title = "保留" if section == "include" else "排除"
        arrow.setFullText(f"{'▴' if expanded else '▾'} {count} 项 · {summary}")
        arrow.setAccessibleName(f"{'收起' if expanded else '展开'}{title}条件 · {count} 项 · {summary}")
        arrow.setToolTip(summary)
        arrow.setVisible(count > 0)
        if expanded:
            self._size_conditions(section)

    def _size_conditions(self, section):
        scroll = self.section_scrolls[section]
        rows = self.section_layouts[section]
        rows.invalidate()
        width = max(1, self.section_boxes[section].width() - 24)
        height = rows.heightForWidth(width) if rows.hasHeightForWidth() else rows.sizeHint().height()
        maximum = min(250, max(100, self.window().height() // 4))
        scroll.setFixedHeight(min(maximum, max(28, height)))

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()

    def set_plan(self, plan: FilterPlan, *, force=False):
        plan = plan.with_grouped_quick_filters()
        if force or plan != self.applied:
            for section in tuple(self.condition_editors):
                self._discard_editor(section)
            if plan != self.draft:
                self.active_groups = {"include": 0, "exclude": 0}
            self._clear_quick_entries()
            self.collapse_conditions()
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
        for slider in (*self.strength_sliders.values(), *self.quick_strength_sliders.values()):
            slider.setEnabled(not busy)
        self._update_status()

    def set_condition_match_counts(self, counts, *, scope_count):
        self._match_counts = counts
        self._match_count_digits = len(str(scope_count))
        self._refresh_condition_counts()

    def _refresh_condition_counts(self):
        # While the next slider value is being processed, show the count for
        # the results still on screen. Both are replaced by the same update.
        plan = self.applied if self._strength_is_live() else self.draft
        for (side, index, ci), label in self.condition_count_labels.items():
            condition = getattr(plan, side)[index].filters[ci]
            count = self._match_counts.get(condition)
            metrics = label.fontMetrics()
            digits = self._match_count_digits
            widest_digit = max("0123456789", key=metrics.horizontalAdvance)
            sample = f"{10 ** digits - 1:,}".replace("9", widest_digit)
            width = metrics.horizontalAdvance(f"匹配 {sample} 张") + 2
            if label.minimumWidth() != width:
                label.setFixedWidth(width)
            label.setText(f"匹配 {count:,} 张" if count is not None else "")

    def _strength_is_live(self):
        return (self._live_available and not self.clear_context_on_apply
                and self.applied.reference == self.draft.reference and same_filter_criteria(self.applied, self.draft))

    def _update_status(self):
        dirty = self.has_pending_edits
        live = self._strength_is_live()
        text = ("正在筛选…" if self._busy else self.error or
                ("修改未应用" if dirty else "拖动滑块即更新" if self.strength_sliders and self._live_available else
                 "条件已应用" if self.applied.has_conditions else "添加条件开始筛选"))
        self.status_label.setText(text)
        self.status_label.setToolTip(text)
        self.clear_button.setVisible(not self.reference_mode or self.draft.has_refinements or self.applied.has_refinements)
        for (section, _, _), slider in self.strength_sliders.items():
            effect = "宽松：排除更多图片；严格：排除更少图片。" if section == "exclude" else "宽松：保留更多图片；严格：保留更少图片。"
            slider.setToolTip(effect + ("拖动立即更新图片墙，无需应用。" if live else "搜索后可拖动实时调整。") + "\n数值是相对匹配强度，不是识别概率。")

    @property
    def has_pending_edits(self):
        return bool(self.condition_editors or any(field.text().strip() for field in self.quick_fields.values())
                    or self.clear_context_on_apply or (self.draft != self.applied and not self._strength_is_live()))

    def clear_draft(self):
        self.strengthFinished.emit()
        for section in tuple(self.condition_editors):
            self._discard_editor(section)
        self._clear_quick_entries()
        self.active_groups = {"include": 0, "exclude": 0}
        self.collapse_conditions()
        self.draft = FilterPlan(reference=self.draft.reference) if self.reference_mode else FilterPlan()
        self.clear_context_on_apply = not self.reference_mode
        self.error = ""
        self._render()
        self.draftChanged.emit()

    def _clear_and_apply(self):
        self.clear_draft()
        self._apply_draft()

    def set_inspect_count(self, count):
        self.inspect_button.setText(f'查看排除 · {count}')
        self.inspect_button.setVisible(bool(count))

    def _render(self):
        self.strength_sliders.clear()
        self.condition_rows.clear()
        self.condition_count_labels.clear()
        self.group_mode_buttons.clear()
        self.group_selectors.clear()
        for section in ("include", "exclude"):
            self._clear_layout(self.section_layouts[section])
            groups = self._groups(section)
            count = sum(len(group.filters) for group in groups)
            show_groups = count > 0
            self.section_scrolls[section].setVisible(show_groups)
            self.section_footers[section].setVisible(show_groups)
            for index, group in enumerate(groups):
                self._render_group(section, index, group)
            self._select_group(section, min(self.active_groups[section], len(groups) - 1))
            self._quick_strength_rows[section][2].setVisible(bool(self.quick_fields[section].text().strip()))
            self._show_section_details(section)
        self._fit_quick_strength()
        self._refresh_condition_counts()
        self._update_status()

    def _render_group(self, section, index, group):
        rows = self.section_layouts[section]
        title = "保留" if section == "include" else "排除"
        group_title = f"{title}第 {index + 1} 组"
        multiple_groups = len(self._groups(section)) > 1
        if not multiple_groups and len(group.filters) < 2:
            if group.filters:
                self._render_condition(rows, section, index, 0, group.filters[0], group_title)
            return
        if index > 0:
            between = QLabel("或")
            between.setProperty("role", "muted")
            rows.addWidget(between)
        header_widget = QWidget()
        header_widget.setObjectName("filterSectionHeader")
        header = WrappingLayout(header_widget, spacing=5)
        rows.addWidget(header_widget)
        if multiple_groups:
            caption = QPushButton(f"第 {index + 1} 组")
            caption.setObjectName("filterGroupSelect")
            caption.setCheckable(True)
            caption.setAccessibleName(f"选择{title}第 {index + 1} 组")
            caption.setToolTip("将顶部输入和新增条件添加到本组")
            caption.clicked.connect(lambda _checked=False, s=section, i=index: self._select_group(s, i))
            self.group_selectors[section, index] = caption
            header.addWidget(caption)
        if len(group.filters) > 1:
            header.addWidget(self._match_mode_controls(section, index, group, group_title))
        remove = QPushButton("×")
        remove.setFixedWidth(22)
        remove.setAccessibleName("删除" + group_title)
        remove.setToolTip("删除本组条件")
        remove.clicked.connect(lambda checked=False, s=section, i=index: self.remove_group(s, i))
        header.addWidget(remove)
        for ci, condition in enumerate(group.filters):
            self._render_condition(rows, section, index, ci, condition, group_title)

    def _match_mode_controls(self, section, index, group, group_title):
        controls = QWidget()
        row = QHBoxLayout(controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        choices = QButtonGroup(controls)
        for value, label in (("all", "全部满足"), ("any", "任一满足")):
            button = QPushButton(label)
            button.setObjectName("filterGroupMatch")
            button.setAccessibleName(f"{group_title} · {label}")
            explanation = "每一项都要达到各自的门槛" if value == "all" else "至少一项达到自己的门槛"
            if any(f.kind == "semantic" for f in group.filters):
                explanation += "。画面内容由模型估计"
            button.setToolTip(explanation)
            button.setCheckable(True)
            button.setChecked(group.match_mode == value)
            choices.addButton(button)
            button.toggled.connect(lambda checked, s=section, i=index, m=value: self.set_group_mode(s, i, m) if checked else None)
            self.group_mode_buttons[section, index, value] = button
            row.addWidget(button)
        return controls

    def _render_condition(self, rows, section, index, ci, condition, group_title):
        row_widget = QWidget()
        row_widget.setObjectName("filterCondition")
        row_widget.setFixedHeight(30)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(2, 0, 0, 0)
        row_layout.setSpacing(3)
        if condition.kind == "color":
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            swatch.setStyleSheet(f"background: {QColor(*condition.value).name()}; border-radius: 2px;")
            row_layout.addWidget(swatch)
        text = self.label_for(condition)
        edit = ConditionNameButton(text)
        edit.setObjectName("filterConditionName")
        edit.setMinimumWidth(42)
        edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        edit.setAccessibleName(text)
        edit.setToolTip(text + "\n点击编辑此条件")
        edit.clicked.connect(lambda checked=False, s=section, i=index, c=ci: self.edit_condition(s, i, c))
        row_layout.addWidget(edit, 3)
        if condition.kind in SCORED_FILTER_KINDS:
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            slider.setMinimumWidth(40)
            slider.setMaximumWidth(160)
            slider.setValue(condition.score_threshold or 0)
            slider.setAccessibleName(f"{group_title} · {text} · 匹配强度")
            slider.setProperty("filterSection", section)
            self.strength_sliders[section, index, ci] = slider
            row_layout.addWidget(slider, 1)
            number = QLabel(str(slider.value()))
            number.setFixedWidth(max(24, number.fontMetrics().horizontalAdvance("100")))
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row_layout.addWidget(number)
            slider.valueChanged.connect(lambda value, label=number: label.setText(str(value)))
            slider.valueChanged.connect(lambda value, s=section, i=index, c=ci: self._change_strength(s, i, c, value))
            slider.sliderReleased.connect(self.strengthFinished)
            slider.setEnabled(not self._busy)
            count = QLabel()
            count.setProperty("role", "muted")
            count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            count.setToolTip("当前范围内单独达到这项门槛的图片数")
            self.condition_count_labels[section, index, ci] = count
            row_layout.addWidget(count)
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
        self._refresh_condition_counts()
        self._update_status()
        self.strengthChanged.emit(self.draft)

    def _groups(self, section):
        groups = list(getattr(self.draft, section))
        return groups if any(group.filters for group in groups) else groups[:1] or [FilterGroup()]

    def _select_group(self, section, index):
        self.active_groups[section] = index
        for (side, group_index), button in self.group_selectors.items():
            if side == section:
                button.setChecked(group_index == index)
        multi = len(self._groups(section)) > 1
        target = f"第 {index + 1} 组" if multi else ""
        placeholder = f"输入画面内容，按回车加入{target}并搜索" if multi else QUICK_SEARCH_PLACEHOLDER
        field = self.quick_fields[section]
        field.setPlaceholderText(placeholder)
        field.setToolTip(("在本次节点的候选图中筛选。" if self.reference_mode else "") + placeholder)
        self.section_buttons[section].setText(f"添加到{target}…" if multi else "添加筛选项…")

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
        self.active_groups[section] = len(groups) - 1
        self._set_groups(section, groups)
        scroll = self.section_scrolls[section]
        bar = scroll.verticalScrollBar()
        QTimer.singleShot(0, scroll, lambda: bar.setValue(bar.maximum()))

    def remove_group(self, section, index):
        self._discard_editor(section)
        groups = self._groups(section)
        groups.pop(index)
        if self.active_groups[section] >= index:
            self.active_groups[section] = max(0, self.active_groups[section] - 1)
        self._set_groups(section, groups)

    def set_group_mode(self, section, index, mode):
        groups = self._groups(section)
        if groups[index].match_mode == mode:
            return
        self.strengthFinished.emit()
        groups[index] = replace(groups[index], match_mode=mode)
        for side, (editor, _, condition_index) in tuple(self.condition_editors.items()):
            if condition_index is None and editor.has_empty_text():
                self._discard_editor(side)
        applied_groups = not self.has_pending_edits
        self.draft = replace(self.draft, **{section: tuple(groups)})
        self._select_group(section, index)
        if button := self.group_mode_buttons.get((section, index, mode)):
            button.setChecked(True)
            button.setFocus(Qt.FocusReason.OtherFocusReason)
        self._show_section_details(section)
        self.error = ""
        self._update_status()
        if applied_groups:
            self.matchModeChanged.emit(self.draft)
        self.draftChanged.emit()

    def remove_condition(self, section, index, condition_index):
        editor = self.condition_editors.get(section)
        if editor and editor[1] == index and editor[2] is not None:
            self._discard_editor(section)
        groups = self._groups(section)
        conditions = list(groups[index].filters)
        conditions.pop(condition_index)
        groups[index] = replace(groups[index], filters=tuple(conditions))
        self._set_groups(section, groups)

    def edit_condition(self, section, index, condition_index=None):
        self.strengthFinished.emit()
        self._editing_sections.add(section)
        self._close_conditions_preview()
        self._show_section_details(section)
        if section in self.condition_editors:
            self.condition_editors[section][0].setFocus()
            return
        self._select_group(section, index)
        groups = self._groups(section)
        condition = groups[index].filters[condition_index] if condition_index is not None else None
        parent = self.section_details[section]
        editor = FilterConditionEditor(condition=condition, label_for=self.label_for,
                                       pick_values=self.pick_values, parent=parent)
        self.condition_editors[section] = (editor, index, condition_index)
        editor.confirmed.connect(lambda: self._confirm_editor(section))
        editor.cancelled.connect(lambda: self._cancel_editor(section))
        editor.text_input.returnPressed.connect(lambda s=section: self._apply_draft(submitting_editor=s))
        parent.layout().addWidget(editor)
        editor.show()
        editor.setFocus()
        self._update_status()
        self.draftChanged.emit()

    def _confirm_editor(self, section):
        condition = self.condition_editors[section][0].condition()
        if condition is not None:
            self._commit_editor(section, condition)
            self.section_buttons[section].setFocus()

    def _commit_editor(self, section, condition):
        _, index, condition_index = self.condition_editors[section]
        self._discard_editor(section)
        self.put_condition(section, index, condition, condition_index)

    def _discard_editor(self, section):
        entry = self.condition_editors.pop(section, None)
        if entry is not None:
            editor = entry[0]
            editor.parentWidget().layout().removeWidget(editor)
            editor.hide()
            editor.deleteLater()

    def _cancel_editor(self, section):
        self._discard_editor(section)
        self.section_buttons[section].setFocus()
        self._update_status()
        self.draftChanged.emit()

    def put_condition(self, section, index, condition, condition_index=None):
        groups = self._groups(section)
        conditions = list(groups[index].filters)
        if condition_index is None:
            conditions.append(condition)
        else:
            conditions[condition_index] = condition
        groups[index] = replace(groups[index], filters=tuple(conditions))
        self._set_groups(section, groups)
