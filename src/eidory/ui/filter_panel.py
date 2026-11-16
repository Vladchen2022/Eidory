from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable

from PySide6.QtCore import QPoint, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QColor
from eidory.ui.theme_colors import set_theme_style
from PySide6.QtWidgets import (
    QBoxLayout, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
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

QUICK_SEARCH_PLACEHOLDER = "输入搜索词，搜索语义，按回车就行了。"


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
    quickStrengthChanged = Signal(object)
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
        self.section_windows: dict[str, QDialog] = {}
        self.section_scrolls: dict[str, QScrollArea] = {}
        self.section_layouts: dict[str, QVBoxLayout] = {}
        self.section_footers: dict[str, QWidget] = {}
        self.condition_rows: dict[tuple[str, int, int], QWidget] = {}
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
            QDialog#filterConditionWindow QLabel { background: transparent; }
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
            slider.setToolTip(effect + "\n输入搜索词后按回车。搜索完成后，拖动可实时调整匹配强度。")
            strength_row.addWidget(slider, 1)
            strength_row.addWidget(QLabel("严格"))
            number = QLabel(str(slider.value()))
            number.setMinimumWidth(number.fontMetrics().horizontalAdvance("100"))
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            strength_row.addWidget(number)
            slider.valueChanged.connect(lambda value, label=number: label.setText(str(value)))
            slider.valueChanged.connect(lambda value, side=section: self._change_quick_strength(side, value))
            slider.sliderReleased.connect(self.strengthFinished)
            self.quick_strength_sliders[section] = slider
            self.quick_strength_values[section] = number
            line.addWidget(strength)
            layout.addLayout(line)
            self.quick_fields[section] = field

            details = QPushButton()
            details.setToolTip(f"查看或编辑{title}的筛选条件")
            details.clicked.connect(lambda _checked=False, side=section: self.toggle_conditions(side))
            details_row = QHBoxLayout()
            details_row.setSpacing(6)
            details_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
            details_row.addWidget(details, alignment=Qt.AlignmentFlag.AlignLeft)
            layout.addLayout(details_row)
            self._quick_strength_rows[section] = (line, details_row, strength)
            columns.addWidget(box, 1, Qt.AlignmentFlag.AlignTop)

            dialog = QDialog(self, Qt.WindowType.Tool)
            dialog.setObjectName("filterConditionWindow")
            dialog.setWindowTitle(f"{title}条件")
            dialog.setMinimumWidth(335)
            dialog_layout = QVBoxLayout(dialog)
            dialog_layout.setContentsMargins(10, 10, 10, 10)
            dialog_layout.setSpacing(6)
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
            dialog_layout.addWidget(scroll, 1)

            footer = QWidget()
            footer.setObjectName("filterGroupFooter")
            footer_row = QHBoxLayout(footer)
            footer_row.setContentsMargins(0, 5, 0, 0)
            footer_row.addStretch(1)
            add_group = QPushButton(f"新建{title}组")
            add_group.setToolTip("添加一组独立的排除条件" if section == "exclude" else "添加一组独立的保留条件")
            add_group.clicked.connect(lambda checked=False, side=section: self.add_group(side))
            footer_row.addWidget(add_group)
            dialog_layout.addWidget(footer)
            self.section_boxes[section] = box
            self.section_buttons[section] = details
            self.section_windows[section] = dialog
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
        field = self.quick_fields[section]
        text = field.text().strip()
        old = getattr(self.draft, "quick_" + section)
        controls = self._quick_strength_rows[section][2]
        if controls.isHidden():
            controls.show()
            self._fit_quick_strength()
        field.setToolTip(self._quick_scope_hint())
        condition = (old if old and old.kind == "semantic" and old.value == text else
                     SearchFilter("semantic", text, self.quick_strength_sliders[section].value()) if text else None)
        self.draft = replace(self.draft, **{"quick_" + section: condition})
        self._update_status()
        self.quickChanged.emit()

    def _change_quick_strength(self, section, value):
        key = "quick_" + section
        condition = getattr(self.draft, key)
        if condition is None or condition.kind != "semantic":
            return
        self.draft = replace(self.draft, **{key: replace(condition, score_threshold=value)})
        self._update_status()
        if self._live_available and same_filter_criteria(self.applied, self.draft):
            self.quickStrengthChanged.emit(self.draft)
        self.quickChanged.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_quick_strength()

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
            details = self.section_buttons[section]
            fits_below = details.sizeHint().width() + lower.spacing() + controls.sizeHint().width() <= available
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
        for field in self.quick_fields.values():
            field.setPlaceholderText('在结果中搜索，按回车' if active else QUICK_SEARCH_PLACEHOLDER)
        self._render()

    def _quick_scope_hint(self):
        return '只筛选本次节点关键词搜到的候选图。' if self.reference_mode else ''

    def hideEvent(self, event):
        for dialog in self.section_windows.values():
            dialog.hide()
        super().hideEvent(event)

    def toggle_conditions(self, section):
        dialog = self.section_windows[section]
        if dialog.isVisible():
            dialog.hide()
            return
        for other in self.section_windows.values():
            other.hide()
        if not any(group.filters for group in self._groups(section)):
            self.edit_condition(section, 0)
            return
        button = self.section_buttons[section]
        origin = button.mapToGlobal(QPoint(0, button.height() + 5))
        available = button.screen().availableGeometry()
        width = min(available.width(), max(460, min(590, self.section_boxes[section].width())))
        dialog.resize(width, 160)
        self._size_conditions(section)
        x = max(available.left(), min(origin.x(), available.right() - dialog.width()))
        y = max(available.top(), min(origin.y(), available.bottom() - dialog.height() - 30))
        dialog.move(x, y)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _size_conditions(self, section):
        dialog = self.section_windows[section]
        scroll = self.section_scrolls[section]
        rows = self.section_layouts[section]
        rows.invalidate()
        width = max(1, dialog.width() - 36)
        height = rows.heightForWidth(width) if rows.hasHeightForWidth() else rows.sizeHint().height()
        footer = self.section_footers[section]
        footer_height = footer.sizeHint().height() + 6 if not footer.isHidden() else 0
        available = dialog.screen().availableGeometry()
        maximum = min(440, available.height() - 100)
        dialog.resize(dialog.width(), min(maximum, max(60, height + footer_height + 22)))
        if dialog.isVisible() and dialog.frameGeometry().bottom() > available.bottom():
            dialog.move(dialog.x(), max(available.top(), available.bottom() - dialog.frameGeometry().height()))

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
        for slider in (*self.strength_sliders.values(), *self.quick_strength_sliders.values()):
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

    def set_inspect_count(self, count):
        self.inspect_button.setText(f'查看排除 · {count}')
        self.inspect_button.setVisible(bool(count))

    def _render_quick_fields(self):
        for section, field in self.quick_fields.items():
            condition = getattr(self.draft, "quick_" + section)
            value = str(condition.value) if condition else ""
            if field.text().strip() != value:
                blocked = field.blockSignals(True)
                field.setText(value)
                field.blockSignals(blocked)
            legacy_filename = condition is not None and condition.kind == "filename"
            field.setToolTip("这是旧版保存的文件名搜索。修改文字后将按语义搜索。"
                             if legacy_filename else self._quick_scope_hint())
            self._quick_strength_rows[section][2].setVisible(not legacy_filename)
            if condition is not None and not legacy_filename:
                value = condition.score_threshold or 0
                slider = self.quick_strength_sliders[section]
                with QSignalBlocker(slider):
                    slider.setValue(value)
                self.quick_strength_values[section].setText(str(slider.value()))

    def _render(self):
        self._render_quick_fields()
        self.strength_sliders.clear()
        self.condition_rows.clear()
        for section in ("include", "exclude"):
            self._clear_layout(self.section_layouts[section])
            groups = self._groups(section)
            count = sum(len(group.filters) for group in groups)
            show_groups = count > 0
            title = "保留" if section == "include" else "排除"
            details = self.section_buttons[section]
            details.setText(f"筛选条件 · {count} ▾" if count else "添加筛选项…")
            details.setAccessibleName(f"{title}条件 · {count} 项" if count else f"{title}：添加筛选项")
            self.section_footers[section].setVisible(show_groups)
            for index, group in enumerate(groups):
                self._render_group(section, index, group, show_groups=show_groups)
            if self.section_windows[section].isVisible():
                self._size_conditions(section)
        self._fit_quick_strength()
        self._update_status()

    def _render_group(self, section, index, group, *, show_groups):
        rows = self.section_layouts[section]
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
        parent = self.section_windows[section]
        dialog = FilterEditorDialog(condition=condition, label_for=self.label_for, pick_values=self.pick_values,
                                    parent=parent if parent.isVisible() else self)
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
