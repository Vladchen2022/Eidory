"""Embedded preview pages for local Qwen generation and masked image editing."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sqlite3
from weakref import ref

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QImage, QPainter, QShortcut, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSpinBox,
    QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from eidory.core.comfy_reference import ACTIVE_STATES, STATE_LABELS, connection_message
from eidory.core.edit_tone import tone_options, TonePreview
from eidory.core.image_loader import open_local_image, srgb_pixels
from eidory.core.image_upscale import digest
from eidory.core.media_types import is_supported_image
from eidory.core.preview_ai import MAX_CREATION_REFERENCES, PreviewAIJobs, raster_mask, reference_crop
from eidory.ui.creation_references import CreationReferences
from eidory.ui.image_upscale import WipeComparison
from eidory.ui.wrapping_layout import WrappingLayout
from eidory.ui.tone_preview import LatestTonePreview

LABELS = dict(STATE_LABELS, applied='已替换，原图已移入回收站', restored='此前已恢复原图',
              waiting='等待处理', board='已加入看板 · 待归档')
DEFAULT_EDIT_PROMPT = '去掉涂选区域的文字，补全原来的背景。'
DEFAULT_WHOLE_EDIT_PROMPT = '去掉图片中的文字，补全原来的背景。'


def read_image(path):
    with open_local_image(path) as original:
        image = srgb_pixels(original).convert('RGBA')
        data = image.tobytes()
        return QImage(data, image.width, image.height, image.width*4, QImage.Format.Format_RGBA8888).copy()


def same_source(job, current):
    """Reuse normalized pixels only after proving the current source is unchanged."""
    if not job or current != job.get('source_path') or not job.get('original_path'):
        return False
    try:
        current_stat, backup_stat = Path(current).stat(), Path(job['original_path']).stat()
        return ((current_stat.st_size, current_stat.st_mtime_ns) == (backup_stat.st_size, backup_stat.st_mtime_ns)
                and digest(current) == job.get('source_digest'))
    except OSError:
        return False


class MaskCanvas(WipeComparison):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.strokes, self.redo_strokes = [], []
        self.diameter, self.erase, self.show_mask = .08, False, True
        self.stroke = None
        self.space = False
        self.overlay = QImage()
        self.hover = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName('遮罩画布：红色为修改区域；按住空格拖动，滚轮缩放')

    def image_rect(self):
        w, h = self.before.width()*self.scale, self.before.height()*self.scale
        return QRectF((self.width()-w)/2+self.pan.x(), (self.height()-h)/2+self.pan.y(), w, h)

    def point(self, position, *, clamp=False):
        rect = self.image_rect()
        if self.before.isNull() or rect.width() <= 0 or (not clamp and not rect.contains(position)):
            return None
        return [max(0., min(1., (position.x()-rect.x())/rect.width())),
                max(0., min(1., (position.y()-rect.y())/rect.height()))]

    def rebuild(self):
        if not self.before.isNull():
            size = self.before.size().scaled(1400, 1400, Qt.AspectRatioMode.KeepAspectRatio)
            mask = raster_mask(self.strokes, (size.width(), size.height()))
            data = mask.tobytes()
            alpha = QImage(data, mask.width, mask.height, mask.width, QImage.Format.Format_Grayscale8).copy()
            self.overlay = QImage(mask.width, mask.height, QImage.Format.Format_ARGB32)
            self.overlay.fill(QColor(255, 55, 55, 105))
            self.overlay.setAlphaChannel(alpha)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.show_mask and not self.overlay.isNull():
            painter = QPainter(self)
            painter.setOpacity(.4)
            painter.drawImage(self.image_rect(), self.overlay)
            painter.end()
        if self.hover is not None and not self.space and not self.before.isNull():
            painter = QPainter(self)
            painter.setClipRect(self.image_rect())
            painter.setPen(QColor('white'))
            radius = self.diameter*min(self.before.width(), self.before.height())*self.scale/2
            painter.drawEllipse(self.hover, radius, radius)

    def mousePressEvent(self, event):
        point = self.point(event.position())
        if not self.space and event.button() == Qt.MouseButton.LeftButton and point:
            self.setFocus()
            if len(self.strokes) >= 4000 or sum(len(s['points']) for s in self.strokes) >= 99_000:
                return
            self.stroke = dict(points=[point], diameter=self.diameter, erase=self.erase)
            self.strokes.append(self.stroke)
            self.redo_strokes.clear()
            self.rebuild()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self.hover = event.position()
        if self.stroke:
            point = self.point(event.position(), clamp=True)
            if point and point != self.stroke['points'][-1] and len(self.stroke['points']) < 1000:
                self.stroke['points'].append(point)
                self.rebuild()
        else:
            super().mouseMoveEvent(event)
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.space else Qt.CursorShape.CrossCursor)
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.stroke:
            self.stroke = None
            self.changed.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space = True
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.space = False
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.space = False
        super().focusOutEvent(event)

    def undo(self):
        if self.strokes:
            self.redo_strokes.append(self.strokes.pop())
            self.rebuild()
            self.changed.emit()

    def redo(self):
        if self.redo_strokes:
            self.strokes.append(self.redo_strokes.pop())
            self.rebuild()
            self.changed.emit()

    def clear(self):
        self.strokes.clear()
        self.redo_strokes.clear()
        self.rebuild()
        self.changed.emit()


class PreviewAIPanel(QDialog):
    def __init__(self, controller, image, mode, parent=None, embedded=False, references=(), board=None):
        super().__init__(parent, Qt.WindowType.Widget if embedded else Qt.WindowType.Window)
        self.c, self.image, self.mode = controller, image, mode
        self.board = board
        self.reference_draft_key = sha256(','.join(str(i) for i in sorted(
            item['image_id'] for item in references)).encode()).hexdigest()[:20] if references else None
        self.image_id = image.id if image else None
        self.job_id, self.load_key = None, None
        self.tone_dirty = False
        self.tone_cache = None
        self.tone_cache_job = None
        self.tone_ready = False
        self.tone_timer = QTimer(self)
        self.tone_timer.setSingleShot(True)
        self.tone_timer.setInterval(180)
        self.tone_timer.timeout.connect(lambda: self.c.adjust_tone(self))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(('AI 编辑 · '+image.file_name) if mode=='edit' and image else
                            '多图参考生图' if mode == 'reference' else 'AI 生图')
        self.resize(1100, 780)
        root = QVBoxLayout(self)
        header = QHBoxLayout()
        self.back = QPushButton('← 返回预览' if embedded else '关闭')
        self.back.setToolTip('返回预览；任务在后台继续，候选结果和草稿保留（Esc）')
        self.back.clicked.connect(self.close)
        header.addWidget(self.back)
        header.addWidget(QLabel('千问官方 Turbo · 8 步 · 本机处理'))
        header.addStretch()
        self.history = QComboBox()
        self.history.setMinimumWidth(240)
        self.history.setMaximumWidth(420)
        self.history.setAccessibleName('生图编辑任务与历史结果')
        self.history.currentIndexChanged.connect(self.select_job)
        if mode != 'reference':
            header.addWidget(self.history)
        else:
            self.history.setParent(self)
            self.history.hide()
        root.addLayout(header)
        self.result_summary = QLabel()
        self.result_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.result_summary.setWordWrap(True)
        self.result_summary.setMaximumHeight(60)
        root.addWidget(self.result_summary)
        splitter = QSplitter()
        sidebar = QWidget()
        sidebar.setMinimumWidth(260)
        sidebar.setMaximumWidth(390 if mode == 'edit' else 510)
        form = QVBoxLayout(sidebar)
        form.setContentsMargins(0, 4, 12, 4)
        if mode != 'edit':
            self.references = CreationReferences(self.c.w.store, references, allow_library=mode == 'generate')
            form.addWidget(self.references, 2)
        if mode == 'generate':
            def size_reference_section():
                form.setStretchFactor(self.references, 2 if self.references.cards else 0)

            self.references.changed.connect(size_reference_section)
            size_reference_section()
            self.references.add_from_library.clicked.connect(lambda: self.c.pick_library_references(self))
            self.add_preview_reference = None
            if embedded and image and not image.is_missing and is_supported_image(image.file_path):
                self.add_preview_reference = QPushButton('加入当前预览图')
                self.add_preview_reference.clicked.connect(lambda: self.add_references([image]))
                form.addWidget(self.add_preview_reference)
        title = QLabel('修改要求（新任务）' if mode == 'edit' else '新画面描述')
        form.addWidget(title)
        self.prompt = QPlainTextEdit()
        self.prompt.setAccessibleName(title.text())
        self.prompt.setPlaceholderText(DEFAULT_WHOLE_EDIT_PROMPT if mode == 'edit' else '描述主体、环境、构图、光线和画面风格。')
        self.prompt.setMinimumHeight(140)
        form.addWidget(self.prompt, 1)
        self.canvas = MaskCanvas()
        self.comparison = WipeComparison()
        self.comparison.after_label = 'AI 编辑结果'
        self.comparison.empty_text = '编辑完成后，在这里对比结果。' if mode == 'edit' else '生成完成后，在这里审核结果。'
        self.tabs = QTabWidget()
        if mode == 'edit':
            self.tabs.addTab(self.canvas, '涂选区域')
            result_page = QWidget()
            result_layout = QVBoxLayout(result_page)
            result_layout.setContentsMargins(0, 0, 0, 0)
            result_layout.addWidget(self.comparison, 1)
            self.comparison.setMinimumHeight(200)
            self.tone_group = QGroupBox('结果色调 · 涂选区域')
            tone_grid = QGridLayout(self.tone_group)
            tone_grid.setVerticalSpacing(4)
            tone_grid.setContentsMargins(8, 6, 8, 6)
            tone_grid.setColumnStretch(1, 1)
            tone_grid.setColumnMinimumWidth(3, 16)
            tone_grid.setColumnStretch(5, 1)
            self.tone_match = QCheckBox('自动匹配原图亮度')
            self.tone_match.toggled.connect(self.tone_changed)
            tone_grid.addWidget(self.tone_match, 0, 0, 1, 3)
            self.tone_sliders, self.tone_spins = {}, {}
            defaults = tone_options()
            controls = [('strength', '匹配强度', 0, 100), ('lightness', '明度', -50, 50),
                        ('contrast', '对比度', 0, 200), ('saturation', '饱和度', 0, 200),
                        ('hue', '色相', -180, 180)]
            for index, (key, label, low, high) in enumerate(controls, start=1):
                row, side = divmod(index, 2)
                column = side * 4
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setMinimumWidth(96)
                spin = QSpinBox()
                slider.setRange(low, high)
                spin.setRange(low, high)
                slider.setValue(defaults[key])
                slider.setTracking(True)
                slider.sliderPressed.connect(self.tone_drag_started)
                slider.sliderReleased.connect(self.tone_drag_finished)
                spin.setValue(defaults[key])
                if key == 'hue':
                    spin.setSuffix('°')
                elif key in ('strength', 'contrast', 'saturation'):
                    spin.setSuffix('%')
                spin.setMinimumWidth(78)
                slider.setAccessibleName(label)
                spin.setAccessibleName(label+'数值')
                slider.valueChanged.connect(spin.setValue)
                spin.valueChanged.connect(slider.setValue)
                spin.valueChanged.connect(self.tone_changed)
                tone_grid.addWidget(QLabel(label), row, column)
                tone_grid.addWidget(slider, row, column + 1)
                tone_grid.addWidget(spin, row, column + 2)
                self.tone_sliders[key], self.tone_spins[key] = slider, spin
            self.tone_match.setToolTip('从未涂选背景估计明度偏差；不会把修改后的物体颜色强制匹配回原图。')
            self.tone_sliders['lightness'].setToolTip('0 不额外调整；向右变亮，向左变暗。')
            contrast_hint = '100% 保留原始对比度。向右拉开深浅差距，向左缩小深浅差距。'
            self.tone_sliders['contrast'].setToolTip(contrast_hint)
            self.tone_spins['contrast'].setToolTip(contrast_hint)
            self.tone_sliders['saturation'].setToolTip('100% 保留原始纯度，0% 去色；不会改动未涂选区域。')
            hue_hint = '0° 保留 AI 原始色相。向左或向右转动色相，也可输入角度微调。'
            self.tone_sliders['hue'].setToolTip(hue_hint)
            self.tone_spins['hue'].setToolTip(hue_hint)
            tone_actions = QHBoxLayout()
            self.tone_reset = QPushButton('还原 AI 原始色调')
            self.tone_reset.clicked.connect(self.reset_tone)
            self.tone_reset.setToolTip('关闭自动匹配，明度和色相归零，对比度和纯度恢复 100%，保留 AI 编辑内容。')
            self.tone_apply = QPushButton('应用调整')
            self.tone_apply.clicked.connect(lambda: self.c.adjust_tone(self))
            tone_actions.addWidget(self.tone_reset)
            tone_actions.addWidget(self.tone_apply)
            tone_grid.addLayout(tone_actions, 3, 0, 1, 7)
            self.tone_info = QLabel()
            self.tone_info.setWordWrap(True)
            self.tone_info.setTextFormat(Qt.TextFormat.PlainText)
            self.tone_info.setMaximumHeight(36)
            tone_grid.addWidget(self.tone_info, 4, 0, 1, 7)
            result_layout.addWidget(self.tone_group)
            self.tabs.addTab(result_page, '结果对比')
            hint = QLabel('空蒙版编辑整张图。涂选后只修改红色区域。\n滚轮缩放 · 按住空格拖动图片')
            hint.setWordWrap(True)
            form.addWidget(hint)
            tools = QHBoxLayout()
            self.eraser = QCheckBox('橡皮擦')
            self.eraser.toggled.connect(lambda v: setattr(self.canvas, 'erase', v))
            tools.addWidget(QLabel('画笔'))
            tools.addWidget(self.eraser)
            self.show_mask = QCheckBox('显示遮罩')
            self.show_mask.setChecked(True)
            self.show_mask.toggled.connect(self.toggle_mask)
            tools.addWidget(self.show_mask)
            form.addLayout(tools)
            self.brush = QSlider(Qt.Orientation.Horizontal)
            self.brush.setRange(1, 50)
            self.brush.setValue(8)
            self.brush.setAccessibleName('画笔大小，占原图短边的百分比')
            self.brush.valueChanged.connect(lambda v: setattr(self.canvas, 'diameter', v/100))
            form.addWidget(self.brush)
            undo_row = QHBoxLayout()
            self.undo = QPushButton('撤销')
            self.redo = QPushButton('重做')
            clear = QPushButton('清空')
            for button, fn in [(self.undo, self.canvas.undo), (self.redo, self.canvas.redo), (clear, self.canvas.clear)]:
                button.clicked.connect(fn)
                undo_row.addWidget(button)
            form.addLayout(undo_row)
            self.feather = QSpinBox()
            self.feather.setRange(0, 64)
            self.feather.setValue(8)
            self.feather.setSuffix(' px · 向内')
            detail = QFormLayout()
            detail.addRow('边缘羽化', self.feather)
            form.addLayout(detail)
            self.canvas.changed.connect(self.mask_changed)
            self.feather.valueChanged.connect(self.queue_draft)
        else:
            self.comparison.before_label = '生成结果'
            self.tabs.addTab(self.comparison, '生成结果')
            self.width_box, self.height_box = QSpinBox(), QSpinBox()
            sizes = QFormLayout()
            for label, box in [('宽度', self.width_box), ('高度', self.height_box)]:
                box.setRange(256, 2048)
                box.setSingleStep(32)
                box.setValue(1024)
                sizes.addRow(label, box)
            form.addLayout(sizes)
            if mode == 'reference':
                preset = QComboBox()
                preset.setAccessibleName('输出尺寸预设')
                for name, size in [('自定义', None), ('方形 · 1024 × 1024', (1024, 1024)),
                                   ('横图 · 1024 × 704', (1024, 704)), ('竖图 · 704 × 1024', (704, 1024))]:
                    preset.addItem(name, size)

                def apply_preset():
                    size = preset.currentData()
                    if size:
                        self.width_box.setValue(size[0])
                        self.height_box.setValue(size[1])

                def sync_preset():
                    with QSignalBlocker(preset):
                        preset.setCurrentIndex(max(0, preset.findData((self.width_box.value(), self.height_box.value()))))

                preset.activated.connect(apply_preset)
                self.width_box.valueChanged.connect(sync_preset)
                self.height_box.valueChanged.connect(sync_preset)
                sizes.insertRow(0, '输出尺寸', preset)
                sync_preset()
                self.count_box = QSpinBox()
                self.count_box.setRange(1, 8)
                self.count_box.setSuffix(' 张')
                sizes.addRow('生成张数', self.count_box)
                self.seed_input = QLineEdit()
                self.seed_input.setPlaceholderText('留空使用随机种子')
                self.seed_input.setMaxLength(20)
                sizes.addRow('种子', self.seed_input)
        self.start = QPushButton('开始编辑' if mode == 'edit' else '开始生图')
        self.start.clicked.connect(controller.generate)
        self.cancel = QPushButton('取消任务')
        self.cancel.clicked.connect(controller.cancel)
        form.addWidget(self.start)
        form.addWidget(self.cancel)
        splitter.addWidget(sidebar)
        if mode == 'reference':
            results = QWidget()
            result_layout = QVBoxLayout(results)
            result_layout.setContentsMargins(0, 4, 0, 0)
            queue_header = QHBoxLayout()
            self.queue_status = QLabel()
            queue_header.addWidget(self.queue_status, 1)
            self.resume_queue = QPushButton('继续队列')
            self.resume_queue.clicked.connect(self.c.resume_reference_queue)
            queue_header.addWidget(self.resume_queue)
            result_layout.addLayout(queue_header)
            self.queue_list = QTreeWidget()
            self.queue_list.setAccessibleName('多图参考任务队列')
            self.queue_list.setHeaderLabels(['状态', '画面描述'])
            self.queue_list.setRootIsDecorated(False)
            self.queue_list.setMaximumHeight(155)
            self.queue_list.setColumnWidth(0, 126)
            self.queue_list.currentItemChanged.connect(self.select_queue_item)
            result_layout.addWidget(self.queue_list)
            result_layout.addWidget(self.tabs, 1)
            splitter.addWidget(results)
        else:
            splitter.addWidget(self.tabs)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)
        footer = WrappingLayout()
        fit, actual = QPushButton('适应窗口'), QPushButton('100%')
        fit.clicked.connect(lambda: self.active_canvas().fit())
        actual.clicked.connect(lambda: self.active_canvas().actual())
        footer.addWidget(fit)
        footer.addWidget(actual)
        self.replace = QPushButton('替换原图')
        self.replace.setVisible(mode == 'edit')
        self.replace.clicked.connect(controller.replace)
        self.save = QPushButton({'edit': '另存副本到图库', 'reference': '加入项目看板'}.get(mode, '保存到图库'))
        self.save.clicked.connect(controller.adopt)
        self.discard = QPushButton('放弃结果')
        self.discard.clicked.connect(controller.discard)
        from eidory.ui.review_actions import describe_review_actions
        describe_review_actions(self.save, self.replace, self.discard, copy_is_generated=mode != 'edit')
        if mode == 'reference':
            self.save.setToolTip('把当前结果加入来源看板，之后可归档到磁盘文件夹。')
            self.reuse = QPushButton('复用参考图')
            self.reuse.clicked.connect(self.reuse_references)
            footer.addWidget(self.reuse)
        for button in (self.save, self.replace, self.discard):
            footer.addWidget(button)
        root.addLayout(footer)
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(6)
        self.progress.setRange(0, 0)
        progress_policy = self.progress.sizePolicy()
        progress_policy.setRetainSizeWhenHidden(True)
        self.progress.setSizePolicy(progress_policy)
        root.addWidget(self.progress)
        self.status = QLabel({
            'edit': '按回车开始编辑。要求留空时使用默认去字指令。',
            'generate': '填写画面描述。参考素材可选，生成结果可保存到图库。',
            'reference': '填写新画面描述，按需要标明每张参考图的用途。',
        }[mode])
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setMaximumHeight(80)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.status)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.draft_timer = QTimer(self)
        self.draft_timer.setSingleShot(True)
        self.draft_timer.setInterval(500)
        self.draft_timer.timeout.connect(self.save_draft)
        self.load_draft(references)
        self.prompt.textChanged.connect(self.queue_draft)
        if mode != 'edit':
            self.references.changed.connect(self.reference_draft_changed)
            self.prompt.textChanged.connect(self.refresh_controls)
            for widget in (self.width_box, self.height_box):
                widget.valueChanged.connect(self.queue_draft)
        if mode == 'reference':
            self.count_box.valueChanged.connect(self.queue_draft)
            self.count_box.valueChanged.connect(self.refresh_controls)
            self.seed_input.textChanged.connect(self.queue_draft)
        shortcut = QShortcut(QKeySequence('Ctrl+Return'), self)
        shortcut.activated.connect(controller.generate)
        if mode == 'edit':
            self.prompt.setToolTip('回车开始编辑，Shift + 回车换行。留空时使用默认去字指令。')
            self.prompt.installEventFilter(self)
            for key, fn in [('Undo', self.canvas.undo), ('Redo', self.canvas.redo)]:
                shortcut = QShortcut(QKeySequence(getattr(QKeySequence.StandardKey, key)), self.canvas)
                shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
                shortcut.activated.connect(fn)
        self.refresh()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress and watched is self.prompt and self._submit_edit_on_enter(event):
            return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event):
        if self.mode == 'edit' and self.tabs.currentWidget() is self.canvas and self._submit_edit_on_enter(event):
            return
        super().keyPressEvent(event)

    def _submit_edit_on_enter(self, event):
        if (event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                or event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier):
            return False
        if not event.isAutoRepeat():
            self.start.click()
        event.accept()
        return True

    def active_canvas(self):
        return self.canvas if self.mode == 'edit' and self.tabs.currentIndex()==0 else self.comparison

    def toggle_mask(self, value):
        self.canvas.show_mask = value
        self.canvas.update()

    def mask_changed(self):
        self.undo.setEnabled(bool(self.canvas.strokes))
        self.redo.setEnabled(bool(self.canvas.redo_strokes))
        self.sync_edit_scope()
        self.queue_draft()

    def default_edit_prompt(self):
        return DEFAULT_EDIT_PROMPT if self.canvas.strokes else DEFAULT_WHOLE_EDIT_PROMPT

    def sync_edit_scope(self):
        self.prompt.setPlaceholderText(self.default_edit_prompt())
        self.feather.setEnabled(bool(self.canvas.strokes))

    def draft_path(self):
        if self.mode == 'reference' and self.reference_draft_key:
            return self.c.repo.root / 'drafts' / f'reference-{self.reference_draft_key}.json'
        return self.c.repo.root/'drafts'/f'{self.mode}-{self.image_id if self.mode=="edit" else "text"}.json'

    def queue_draft(self, *_):
        self.draft_timer.start()

    def save_draft(self):
        draft = {'prompt': self.prompt.toPlainText()}
        if self.mode == 'edit':
            draft.update(strokes=self.canvas.strokes, feather=self.feather.value(),
                         signature=[self.image.file_size, self.image.modified_time_ns] if self.image else None)
        if self.mode != 'edit':
            draft.update(references=self.references.values(), width=self.width_box.value(),
                         height=self.height_box.value())
        if self.mode == 'reference':
            draft.update(count=self.count_box.value(), seed=self.seed_input.text())
        try:
            path = self.draft_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            stage = path.with_suffix('.part')
            stage.write_text(json.dumps(draft, ensure_ascii=False), encoding='utf-8')
            stage.replace(path)
        except OSError as exc:
            self.status.setText('草稿保存失败：'+str(exc))

    def load_draft(self, references):
        try:
            path = self.draft_path()
            if not path.exists() or path.stat().st_size > 8*1024*1024:
                return
            draft = json.loads(path.read_text(encoding='utf-8'))
            if self.mode != 'edit':
                saved = draft.get('references', [])
                if len(saved) > MAX_CREATION_REFERENCES or any(
                    type(item['image_id']) is not int or not isinstance(item.get('instruction'), str)
                    for item in saved
                ):
                    return
                for item in saved:
                    reference_crop(item.get('crop'))
                saved_by_id = {item['image_id']: item for item in saved}
                self.references.set_references(
                    [saved_by_id.get(item['image_id'], item) for item in references] if references else saved_by_id.values())
                self.width_box.setValue(draft.get('width', 1024))
                self.height_box.setValue(draft.get('height', 1024))
            if self.mode == 'reference':
                self.count_box.setValue(draft.get('count', 1))
                self.seed_input.setText(draft.get('seed', ''))
            self.prompt.setPlainText(draft.get('prompt', ''))
            if self.mode=='edit' and self.image and draft.get('signature') == [self.image.file_size, self.image.modified_time_ns]:
                raster_mask(draft['strokes'], (10, 10))  # Validate untrusted persisted coordinates.
                self.canvas.strokes = draft['strokes']
                self.feather.setValue(draft.get('feather', 8))
        except (ValueError, KeyError, TypeError, OSError):
            pass

    def reference_draft_changed(self):
        self.queue_draft()
        self.refresh_controls()

    def add_references(self, images):
        references = self.references.values()
        existing = {item['image_id'] for item in references}
        additions = [image for image in images if image.id not in existing]
        if not additions:
            return '所选图片已在参考素材中。'
        if any(image.is_missing or not is_supported_image(image.file_path) for image in additions):
            return '请选择可用的静态图片。'
        available = MAX_CREATION_REFERENCES - len(references)
        if len(additions) > available:
            return f'还可添加 {available} 张，请减少本次选中的图片。'
        references.extend(dict(image_id=image.id) for image in additions)
        self.references.set_references(references)
        return f'已添加 {len(additions)} 张参考图。'

    def reuse_references(self):
        job = self.job()
        if job and job.get('references'):
            self.references.set_references(job['references'])
            self.prompt.setPlainText(job['prompt'])
            self.width_box.setValue(job['requested_width'])
            self.height_box.setValue(job['requested_height'])
            self.seed_input.setText('')
            self.status.setText('已将本次素材和画面描述带入草稿，可以继续调整。')

    def select_queue_item(self, item, _previous):
        self.history.setCurrentIndex(max(0, self.history.findData(item.data(0, Qt.ItemDataRole.UserRole))) if item else 0)

    def select_job(self, *_):
        if self.tone_dirty:
            self.c.adjust_tone(self, force=True)
        self.c.live_preview.invalidate()
        self.tone_cache = None
        self.tone_cache_job = None
        self.job_id = self.history.currentData()
        self.load_key = None
        job = self.job()
        if job:
            self.status.setText(job.get('error') or LABELS.get(job['state'], job['state']))
        self.c.load_images()
        self.refresh_controls()

    def job(self):
        return self.c.repo.get(self.job_id) if self.job_id else None

    def refresh(self):
        jobs = self.c.repo.all(self.image_id if self.mode=='edit' else None, self.mode)
        with QSignalBlocker(self.history):
            self.history.clear()
            self.history.addItem('当前草稿 / 新任务', None)
            for job in jobs:
                timestamp = datetime.fromisoformat(job['created_at']).astimezone().strftime('%m-%d %H:%M:%S')
                self.history.addItem(f"{timestamp} · {LABELS.get(job['state'], job['state'])} · {job['prompt'][:20]}", job['id'])
            self.history.setCurrentIndex(max(0, self.history.findData(self.job_id)))
        if self.mode == 'reference':
            self.refresh_queue(jobs)
        self.refresh_controls()

    def refresh_queue(self, jobs):
        waiting = sum(j['state'] == 'waiting' for j in jobs)
        active = sum(j['state'] in ACTIVE_STATES for j in jobs)
        self.queue_status.setText(f'任务队列 · {active} 运行中 · {waiting} 等待')
        self.resume_queue.setVisible(bool(waiting and self.c.reference_queue_paused))
        self.resume_queue.setEnabled(not self.c.working)
        jobs = sorted(jobs, key=lambda j: (j['created_at'], -j.get('batch_position', 1)), reverse=True)
        rows = tuple((j['id'], LABELS.get(j['state'], j['state']), j['prompt'], j.get('error')) for j in jobs)
        with QSignalBlocker(self.queue_list):
            if rows != getattr(self, '_queue_rows', None):
                self._queue_rows = rows
                self.queue_list.clear()
                for job_id, state, prompt, error in rows:
                    row = QTreeWidgetItem([state, prompt])
                    row.setData(0, Qt.ItemDataRole.UserRole, job_id)
                    row.setToolTip(0, error or state)
                    row.setToolTip(1, prompt)
                    self.queue_list.addTopLevelItem(row)
            current = next((i for i, row in enumerate(rows) if row[0] == self.job_id), -1)
            self.queue_list.setCurrentItem(self.queue_list.topLevelItem(current) if current >= 0 else None)

    def refresh_controls(self):
        active, job = self.c.repo.active(), self.job()
        busy = self.c.working or self.c.w._database_maintenance_active
        ready = bool(job and job['state']=='ready' and (job['mode'] != 'edit' or job.get('composited')))
        unsettled = bool(self.tone_dirty or (job and job.get('tone_pending')))
        self.result_summary.setText(('当前结果：'+job['prompt'][:180]) if job else '')
        self.result_summary.setToolTip(job['prompt'] if job else '')
        self.result_summary.setVisible(bool(job))
        shared = self.c.w.reference_generation.repo.active() or self.c.w.image_upscaler.repo.active()
        self.start.setEnabled(not busy and not shared and not unsettled)
        self.start.setText('继续核对原任务' if job and job['state']=='paused' else ('开始编辑' if self.mode=='edit' else '开始生图'))
        self.cancel.setEnabled(bool(active) and not busy)
        self.cancel.setText('停止等待' if active and active['state']=='offline' else '取消任务')
        self.history.setEnabled(not busy and not unsettled)
        self.save.setEnabled(ready and not busy and not unsettled)
        self.replace.setEnabled(ready and not busy and not unsettled and self.mode=='edit')
        self.discard.setEnabled(bool(job and job['state'] in {'ready', 'discarded'}) and not busy and not unsettled)
        self.discard.setText('撤销放弃' if job and job['state']=='discarded' else '放弃结果')
        self.progress.setVisible(bool(active or busy))
        if self.mode == 'generate':
            paused = bool(job and job['state'] == 'paused')
            if not paused:
                self.start.setText('按参考图生图' if self.references.cards else '开始生图')
            self.start.setEnabled(not busy and not shared and not active and
                                  (paused or bool(self.prompt.toPlainText().strip())))
            if self.add_preview_reference is not None:
                ids = {item['image_id'] for item in self.references.values()}
                self.add_preview_reference.setEnabled(self.image_id not in ids and len(ids) < MAX_CREATION_REFERENCES)
        if self.mode == 'reference':
            self.save.setText('已加入看板' if job and job.get('board_title') and job['state'] in {'board', 'adopted'}
                              else '加入项目看板')
            waiting = bool(job and job['state'] == 'waiting')
            paused = bool(job and job['state'] == 'paused')
            self.start.setText('继续核对原任务' if paused else f'按参考图生成 · {self.count_box.value()} 张')
            self.start.setEnabled(not busy and not shared and not active and not waiting and
                                  (paused or bool(self.references.cards and self.prompt.toPlainText().strip())))
            self.reuse.setEnabled(bool(job and job.get('references')) and not busy)
            self.cancel.setEnabled(not busy and bool(waiting or (active and job and active['id'] == job['id'])))
            if waiting:
                self.cancel.setText('取消所选等待任务')
        if active and self.job_id == active['id']:
            self.status.setText(active.get('error') or LABELS.get(active['state'], active['state']))
        if self.mode=='edit':
            self.undo.setEnabled(bool(self.canvas.strokes))
            self.redo.setEnabled(bool(self.canvas.redo_strokes))
            self.sync_edit_scope()
            self.sync_tone(job)
            whole_image = bool(job and job.get('whole_image'))
            self.tone_group.setTitle('结果色调 · 整张图' if whole_image else '结果色调 · 涂选区域')
            self.tone_match.setEnabled(not whole_image)
            self.tone_sliders['strength'].setEnabled(self.tone_match.isChecked())
            self.tone_spins['strength'].setEnabled(self.tone_match.isChecked())
            raw_available = bool(job and job.get('file_path') and Path(job['file_path']).with_suffix('.raw.png').is_file())
            self.tone_ready = ready and raw_available
            if not ready and self.tone_cache is not None:
                self.c.live_preview.invalidate()
                self.tone_cache = None
                self.tone_cache_job = None
            self.tone_group.setVisible(bool(job))
            tone_running_here = bool(self.c.tone_rendering and job and self.c.tone_rendering[0] == job['id'])
            self.tone_group.setEnabled(self.tone_ready and self.tone_cache is not None and (not self.c.working or tone_running_here)
                                       and not self.c.w._database_maintenance_active)
            self.tone_group.setToolTip(('仅待审核结果可调整；已放弃的结果请先撤销放弃。' if not ready else
                '原始 AI 结果缓存缺失，无法无损重调。' if not raw_available else
                '正在准备实时预览…' if self.tone_cache is None else ''))
            self.tone_apply.setEnabled(unsettled)

    def tone_values(self):
        return dict(match=self.tone_match.isChecked(), **{key: spin.value() for key, spin in self.tone_spins.items()})

    def sync_tone(self, job):
        if not job or self.tone_dirty:
            return
        options = tone_options((job.get('tone_pending') or {}).get('options', job.get('tone')))
        widgets = [self.tone_match, *self.tone_spins.values(), *self.tone_sliders.values()]
        blockers = [QSignalBlocker(widget) for widget in widgets]
        self.tone_match.setChecked(options['match'])
        for key in self.tone_spins:
            self.tone_spins[key].setValue(options[key])
            self.tone_sliders[key].setValue(options[key])
        del blockers
        report = job.get('tone_report') or {}
        if job.get('whole_image'):
            message = '整图编辑可手动微调色调。'
        else:
            message = report.get('reason') or (f"自动匹配明度补偿 {report.get('offset', 0)*options['strength']/100:+.1f}" if options['match'] else '可手动微调色调。')
        self.tone_info.setText('正在应用最新调整…' if job.get('tone_pending') else message)

    def tone_changed(self, *_):
        if self.mode != 'edit' or not self.job_id or not self.tone_ready:
            return
        self.tone_dirty = True
        # This hot path performs no SQL, file reads or full-resolution work.
        for button in (self.save, self.replace, self.discard, self.start, self.history):
            button.setEnabled(False)
        self.tone_apply.setEnabled(True)
        self.tone_sliders['strength'].setEnabled(self.tone_match.isChecked())
        self.tone_spins['strength'].setEnabled(self.tone_match.isChecked())
        self.c.preview_tone(self)
        if self.tone_sliding():
            self.tone_timer.stop()
        else:
            self.tone_timer.start()

    def tone_sliding(self):
        return self.mode == 'edit' and any(s.isSliderDown() for s in self.tone_sliders.values())

    def tone_drag_started(self):
        self.tone_timer.stop()

    def tone_drag_finished(self):
        if self.tone_dirty:
            self.tone_timer.start(0)

    def reset_tone(self):
        widgets = [self.tone_match, *self.tone_spins.values(), *self.tone_sliders.values()]
        blockers = [QSignalBlocker(widget) for widget in widgets]
        self.tone_match.setChecked(False)
        defaults = tone_options()
        for key in self.tone_spins:
            value = defaults[key]
            self.tone_spins[key].setValue(value)
            self.tone_sliders[key].setValue(value)
        del blockers
        self.tone_changed()

    def closeEvent(self, event):
        self.tone_timer.stop()
        if self.tone_dirty and not self.c.adjust_tone(self, force=True):
            event.ignore()
            return
        self.draft_timer.stop()
        self.save_draft()
        super().closeEvent(event)


class PreviewAI(QObject):
    completed = Signal(object, object)

    def __init__(self, window):
        super().__init__(window)
        self._window = ref(window)
        self.repo = PreviewAIJobs(window.store, window.paths)
        self.reference_queue_paused = any(j['state'] == 'waiting' for j in self.repo.all(mode='reference'))
        self.panel, self.working = None, False
        self.board_write_pending = False
        self.board_exit_prompt_active = False
        self.tone_rendering = None
        self.tone_failed = {}
        self.live_preview = LatestTonePreview(lambda worker: not self.w._closing and
            self.w._start_background_task(worker, name='tone-preview'), self)
        self.live_preview.ready.connect(self.preview_ready)
        self.live_preview.failed.connect(self.preview_failed)
        self.completed.connect(self.finished)
        self.timer = QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.entry = QPushButton('AI 生图 / 编辑')
        self.entry.clicked.connect(self.open_latest)
        window.statusBar().addPermanentWidget(self.entry)
        self.picking_references = False
        self.picker_bar = QWidget()
        row = QHBoxLayout(self.picker_bar)
        row.setContentsMargins(0, 0, 0, 0)
        self.picker_label = QLabel()
        self.picker_label.setWordWrap(True)
        row.addWidget(self.picker_label, 1)
        self.picker_add = QPushButton('添加选中的图片')
        self.picker_add.clicked.connect(self.add_library_references)
        row.addWidget(self.picker_add)
        back = QPushButton('返回 AI 生图')
        back.clicked.connect(self.return_from_reference_picker)
        row.addWidget(back)
        stack = window.center_result_stack
        layout = stack.parentWidget().layout()
        layout.insertWidget(layout.indexOf(stack), self.picker_bar)
        self.picker_bar.hide()
        window.grid_view.selectionChanged.connect(self.refresh_reference_picker)
        stack.currentChanged.connect(self.refresh_reference_picker)
        self.refresh()

    @property
    def w(self):
        return self._window()

    def open(self, image, mode, *, preview=None, job_id=None, resume=True, references=(), board=None):
        if self.w._database_maintenance_active:
            return
        if self.picking_references:
            self.return_from_reference_picker()
            return
        if preview and not preview.annotation_controls.flush(interactive=True):
            return
        if self.panel:
            if not self.panel.close():
                return
        if mode == 'reference' and job_id:
            job = self.repo.get(job_id)
            references = references or job.get('references', ())
            board = board or self.repo.resolve_board(job)
        self.panel = panel = PreviewAIPanel(self, image, mode, preview or self.w, embedded=bool(preview),
                                            references=references, board=board)
        if mode == 'reference' and job_id and not panel.prompt.toPlainText():
            panel.job_id = job_id
            panel.reuse_references()
        panel.finished.connect(lambda _: self.closed(panel))
        if job_id is None and resume:
            jobs = self.repo.all(panel.image_id if mode=='edit' else None, mode)
            latest = next((j for j in jobs if j['state'] in ACTIVE_STATES or j['state'] in {'ready', 'waiting'}), None)
            job_id = latest['id'] if latest else None
        panel.job_id = job_id
        panel.refresh()
        if job_id:
            job = self.repo.get(job_id)
            panel.status.setText(job.get('error') or LABELS.get(job['state'], job['state']))
        if preview:
            preview.show_upscale_panel(panel)
        panel.show()
        panel.raise_()
        self.load_images()

    def closed(self, panel):
        if self.panel is panel:
            self.picking_references = False
            self.picker_bar.hide()
            self.live_preview.invalidate()
            panel.comparison.after_preview = QImage()
            panel.comparison.before_preview = QImage()
            panel.tone_cache = None
            panel.tone_cache_job = None
            self.panel = None
            QTimer.singleShot(0, self.drain_tone)

    def pick_library_references(self, panel):
        w = self.w
        if self.panel is not panel or w._database_maintenance_active:
            return
        panel.save_draft()
        self.picking_references = True
        panel.window().hide()
        if (w.center_result_stack.currentWidget() is not w.grid_view or w.current_creative_project_id
                or w.current_temp_project_id or w.current_search_result_set_project_id):
            w.workspace_chrome.open_library()
        self.refresh_reference_picker()
        self.picker_bar.show()
        if w.isMinimized():
            w.setWindowState(w.windowState() & ~Qt.WindowState.WindowMinimized)
        w.raise_()
        w.activateWindow()
        search = w.filter_panel.quick_fields['include']
        search.setFocus()
        search.selectAll()

    def refresh_reference_picker(self, *_):
        if not self.picking_references:
            return
        w = self.w
        on_wall = w.center_result_stack.currentWidget() is w.grid_view
        count = len(self.panel.references.cards)
        selected = len(w.grid_view.selected_image_ids()) if on_wall else 0
        self.picker_label.setText(f'选择参考图 · 已添加 {count} / {MAX_CREATION_REFERENCES} 张'
                                  + (f' · 当前选中 {selected} 张' if selected else ''))
        self.picker_add.setEnabled(bool(selected and count < MAX_CREATION_REFERENCES))

    def add_library_references(self):
        if not self.picking_references or not self.picker_add.isEnabled():
            return
        panel = self.panel
        count = len(panel.references.cards)
        message = panel.add_references(self.w.grid_view.selected_images())
        if len(panel.references.cards) != count:
            panel.save_draft()
        self.refresh_reference_picker()
        self.w.statusBar().showMessage(message, 5000)

    def return_from_reference_picker(self):
        if not self.picking_references:
            return
        self.picking_references = False
        self.picker_bar.hide()
        window = self.panel.window()
        window.show()
        window.raise_()
        window.activateWindow()
        self.panel.prompt.setFocus()

    def open_latest(self):
        jobs = self.repo.all()
        job = next((j for j in jobs if j['state'] in ACTIVE_STATES or j['state'] in {'ready', 'waiting'}), jobs[0] if jobs else None)
        image = self.w.store.get_image(job['image_id']) if job and job.get('image_id') else self.w.selected_image
        self.open(image, job['mode'] if job else 'generate', job_id=job['id'] if job else None)

    def run(self, operation, callback):
        if self.working or self.w._closing or self.w._database_maintenance_active:
            return False
        self.working = True
        self.w.reference_generation.hold_indexing(True)
        self.refresh()
        def worker():
            try:
                result = operation()
            except Exception as exc:
                logging.getLogger('eidory.runtime').exception('Preview AI operation failed')
                result = exc
            self.completed.emit(callback, result)
        if not self.w._start_background_task(worker, name='preview-ai'):
            self.working = False
            self.w.reference_generation.hold_indexing(False)
            return False
        return True

    def finished(self, callback, result):
        rendering, self.tone_rendering = self.tone_rendering, None
        self.working = False
        self.board_write_pending = False
        if self.w._closing:
            return
        if isinstance(result, Exception):
            if rendering:
                self.tone_failed[rendering[0]] = rendering[1]
            if self.panel:
                self.panel.status.setText(connection_message(result))
            self.w.statusBar().showMessage('AI 生图 / 编辑：'+connection_message(result))
        else:
            try:
                callback(result)
            except Exception as exc:
                logging.getLogger('eidory.runtime').exception('Preview AI result handling failed')
                if self.panel:
                    self.panel.status.setText(connection_message(exc))
        self.refresh()
        self.w.reference_generation.hold_indexing(bool(self.w.reference_generation.active()))
        QTimer.singleShot(0, self.drain_tone)

    def refresh(self):
        jobs = self.repo.all()
        if hasattr(self.w, 'task_center'):
            self.w.task_center.update_counts('ai', jobs)
        count = sum(j['state']=='ready' for j in jobs)
        self.entry.setText(f'AI 生图 / 编辑 · {count} 张待审核' if count else 'AI 生图 / 编辑')
        if self.panel:
            self.panel.refresh()

    def load_images(self):
        panel = self.panel
        if not panel or self.working:
            return
        job = panel.job()
        key = (panel.image_id, panel.job_id, job['state'] if job else None, job.get('render_id') if job else None)
        if panel.load_key == key:
            return
        panel.load_key = key
        current = panel.image.file_path if panel.image and panel.mode=='edit' else None
        source = (job.get('input_path') if job and panel.mode=='edit' and job['state'] != 'applied' else None) or current
        if job and job['state'] == 'applied' and job.get('applied_result_path') and panel.mode == 'edit':
            result = job['applied_result_path']
        else:
            result = job.get('file_path') if job and job['state'] in {'ready','applied','adopted','restored','board'} else None
        cached = panel.tone_cache if panel.tone_cache_job == panel.job_id else None
        prepare = bool(job and job['mode']=='edit' and job['state']=='ready' and job.get('composited')
                       and Path(job['file_path']).with_suffix('.raw.png').is_file())
        def load():
            before = read_image(source) if source else QImage()
            cache = (cached or TonePreview.from_job(job)) if prepare else None
            preview_source = QImage()
            if cache is not None:
                pixels = cache.original
                data = pixels.tobytes()
                preview_source = QImage(data, pixels.width, pixels.height, pixels.width*4, QImage.Format.Format_RGBA8888).copy()
            return (read_image(current) if current and current != source and Path(current).is_file() and not same_source(job, current) else before,
                    before, read_image(result) if result else QImage(),
                    cache, preview_source)
        def done(images):
            if self.panel is not panel or panel.load_key != key:
                return
            current_image, before, after, cache, preview_source = images
            if panel.mode=='edit':
                panel.tone_cache = cache
                panel.tone_cache_job = panel.job_id if cache is not None else None
                panel.canvas.set_image('before', current_image)
                panel.canvas.rebuild()
                panel.comparison.set_image('before', before)
                panel.comparison.set_image('after', after)
                panel.comparison.before_preview = preview_source
                if not after.isNull():
                    panel.tabs.setCurrentIndex(1)
                if panel.tone_dirty:
                    self.preview_tone(panel)
            else:
                panel.comparison.set_image('before', after)
                panel.comparison.set_image('after', QImage())
        self.run(load, done)

    def generate(self):
        panel = self.panel
        if not panel or self.working or not panel.start.isEnabled():
            return
        selected = panel.job()
        if selected and selected['state']=='paused':
            self.run(lambda: self.repo.resume(selected['id']), self.updated)
            return
        prompt, mode, image_id = panel.prompt.toPlainText(), panel.mode, panel.image_id
        if mode == 'edit':
            prompt = prompt.strip() or panel.default_edit_prompt()
        url = self.w.store.get_setting('comfy.url', 'http://127.0.0.1:8188')
        if mode == 'reference':
            board = panel.board or (self.repo.resolve_board(selected) if selected else None)
            if board is None:
                board = self.choose_board(panel)
                if board is None:
                    return
                panel.board = board
            seed_text = panel.seed_input.text().strip()
            if seed_text and (not seed_text.isascii() or not seed_text.isdecimal()):
                panel.status.setText('种子须是 0 至 18446744073709551615 之间的整数。')
                return
            seed = int(seed_text) if seed_text else None
            options = dict(references=panel.references.values(), seed=seed, count=panel.count_box.value(),
                           width=panel.width_box.value(), height=panel.height_box.value(), board=board)
            panel.save_draft()
            def submitted(job):
                if self.panel is panel:
                    panel.job_id = job['id']
                self.updated(job)
            self.reference_queue_paused = False
            self.run(lambda: self.repo.create_reference_batch(prompt, url, **options), submitted)
            return
        drawing = json.loads(json.dumps(panel.canvas.strokes))
        feather = panel.feather.value() if mode=='edit' else 0
        width, height = (panel.width_box.value(), panel.height_box.value()) if mode=='generate' else (1024, 1024)
        references = panel.references.values() if mode == 'generate' else ()
        panel.save_draft()
        def submit():
            job = self.repo.create(image_id, mode, prompt, url, drawing=drawing, feather=feather,
                                   width=width, height=height, references=references)
            return self.repo.submit(job['id'])
        self.run(submit, self.updated)

    def updated(self, job):
        if not job:
            return
        if job['mode'] == 'reference' and job['state'] in {'failed', 'missing', 'paused'}:
            self.reference_queue_paused = True
        panel = self.panel
        if (panel and panel.mode == job['mode'] and (panel.mode != 'edit' or panel.image_id == job.get('image_id'))
                and (job['mode'] != 'reference' or not panel.job_id or panel.job_id == job['id'])):
            panel.job_id = job['id']
            panel.status.setText(job.get('error') or LABELS.get(job['state'], job['state']))
            panel.refresh()
            self.load_images()
        if job['state']=='ready':
            self.w.statusBar().showMessage('AI '+('编辑' if job['mode']=='edit' else '生图')+'已完成，结果待审核。', 15000)

    def poll(self):
        if self.working or self.w._closing or self.w._database_maintenance_active:
            return
        if self.drain_tone():
            return
        job = self.repo.active()
        # Finish a local composite after a crash during download/finalization.
        if not job:
            job = self.repo.pending_composite()
        if job:
            self.run(lambda: self.repo.reconcile(job['id']), self.updated)
        else:
            waiting = self.repo.next_waiting_reference()
            if (waiting and not self.reference_queue_paused and not self.w.reference_generation.repo.active()
                    and not self.w.image_upscaler.repo.active()):
                self.run(lambda: self.repo.start_waiting_reference(waiting['id']), self.updated)
                return
            self.load_images()

    def resume_reference_queue(self):
        self.reference_queue_paused = False
        self.refresh()
        self.poll()

    def preview_tone(self, panel):
        if panel.tone_cache is not None and self.panel is panel:
            self.live_preview.request((id(panel), panel.job_id), panel.tone_cache, panel.tone_values())

    def preview_ready(self, request, image):
        owner, options = request
        panel = self.panel
        if (panel is not None and owner == (id(panel), panel.job_id) and panel.tone_cache is not None
                and (panel.tone_dirty or panel.tone_sliding() or options == panel.tone_values())):
            panel.comparison.set_tone_preview(image)
            panel.tone_info.setText('实时预览；松开滑块后保存完整分辨率结果。')

    def preview_failed(self, request, error):
        panel = self.panel
        if panel is not None and request[0] == (id(panel), panel.job_id):
            panel.status.setText('实时预览失败：'+str(error))

    def adjust_tone(self, panel, *, force=False):
        if panel.mode != 'edit' or not panel.job_id:
            return True
        if panel.tone_sliding() and not force:
            panel.tone_timer.stop()
            return True
        panel.tone_timer.stop()
        try:
            self.repo.queue_tone(panel.job_id, panel.tone_values())
        except (OSError, ValueError) as exc:
            panel.status.setText(str(exc))
            return False
        panel.tone_dirty = False
        panel.refresh_controls()
        self.drain_tone()
        return True

    def drain_tone(self):
        if self.working or self.w._closing or self.w._database_maintenance_active:
            return False
        job = self.repo.pending_tone(self.tone_failed)
        if not job:
            return False
        panel = self.panel
        if panel is not None and panel.job_id == job['id'] and panel.tone_sliding():
            return False
        analysis = panel.tone_cache.analysis if panel is not None and panel.job_id == job['id'] and panel.tone_cache is not None else None
        self.tone_rendering = (job['id'], job['tone_pending']['id'])
        def render():
            result = self.repo.render_tone(job['id'], analysis)
            return result, read_image(result['file_path'])
        def done(result):
            rendered, pixels = result
            panel = self.panel
            if panel and panel.job_id == rendered['id']:
                panel.load_key = (panel.image_id, panel.job_id, rendered['state'], rendered.get('render_id'))
                # An older disk save must never overwrite a newer live frame.
                if (not panel.tone_dirty and not panel.tone_sliding() and not rendered.get('tone_pending')
                        and panel.tone_values() == tone_options(rendered.get('tone'))):
                    self.live_preview.invalidate()
                    panel.comparison.set_image('after', pixels)
                    panel.status.setText('完整分辨率调整已保存，可替换或另存。')
        started = self.run(render, done)
        if not started:
            self.tone_rendering = None
        return started

    def cancel(self):
        selected = self.panel.job() if self.panel and self.panel.mode == 'reference' else None
        if selected and selected['state'] == 'waiting':
            self.run(lambda: self.repo.cancel_waiting_reference(selected['id']), self.updated)
            return
        job = self.repo.active()
        if job and (not self.panel or self.panel.mode != 'reference' or (selected and selected['id'] == job['id'])):
            self.run(lambda: self.repo.cancel(job['id']), self.updated)

    def discard(self):
        panel = self.panel
        job = panel.job() if panel else None
        if job:
            self.run(lambda: self.repo.discard(job['id'], undo=job['state']=='discarded'), self.updated)

    def replace(self):
        job = self.panel.job() if self.panel else None
        if job:
            self.run(lambda: self.repo.replace(job['id'],origin='图片预览中的 AI 编辑替换'), self.media_changed)

    def media_changed(self, image, *, status='图片已更新。原图已移入回收站。'):
        self.w.vector_index.invalidate()
        self.w.image_upscaler.media_changed(image)
        self.w._refresh_embedding_stats()
        if self.panel:
            if self.panel.image_id == image.id:
                self.panel.image = image
                self.panel.canvas.clear()
                self.panel.load_key = None
            self.panel.status.setText(status)
        self.refresh()

    def adopt(self):
        panel = self.panel
        job = panel.job() if panel else None
        if not job or self.working:
            return
        if job['mode'] == 'reference':
            board = self.repo.resolve_board(job) or self.choose_board(panel)
            if board is not None:
                self.board_write_pending = True
                if not self.run(lambda: self.repo.add_to_board(job['id'], board), self.board_added):
                    self.board_write_pending = False
            return
        default = str(Path.home()/'Pictures'/'Eidory Imports'/'AI 生成')
        directory = QFileDialog.getExistingDirectory(panel, '选择永久保存文件夹（保存后自动加入图库）', self.w.store.get_setting('preview_ai.directory', default))
        if not directory:
            return
        self.w.store.set_setting('preview_ai.directory', directory)
        def done(image):
            self.w.image_upscaler.refresh_exported_library()
            if self.panel:
                self.panel.status.setText('已保存并加入图库：'+image.file_path)
            self.w.statusBar().showMessage('AI 图片已保存到图库：'+image.file_name, 12000)
        self.run(lambda: self.repo.adopt(job['id'], directory), done)

    def choose_board(self, parent):
        boards = {}
        for project in self.w.store.list_creative_projects():
            for node in self.w.store.list_creative_nodes(project.id):
                title = self.w._creative_node_path_text(node.id)
                label = f'创作节点 · {title}  (#{node.id})'
                boards[label] = dict(kind='creative', project_id=project.id, node_id=node.id)
        for project in self.w.store.list_temporary_projects(kind='semantic'):
            boards[f'{self.w._temporary_project_label(project)} · {project.name}  (#{project.id})'] = (
                dict(kind='temporary', project_id=project.id))
        if not boards:
            QMessageBox.information(parent, '选择保存看板', '请先新建一个项目看板，再加入这张图片。')
            return None
        label, accepted = QInputDialog.getItem(parent, '选择保存看板', '选择这张生图结果要加入的看板',
                                               list(boards), editable=False)
        return boards.get(label) if accepted else None

    def board_added(self, job):
        board = job['board']
        if board['kind'] == 'creative':
            node = self.w.store.get_creative_node(board['node_id'])
            if node:
                self.w._refresh_after_creative_node_images_changed(node)
        else:
            self.w._refresh_temporary_projects()
            if (self.w.center_result_stack.currentWidget() is self.w.project_board_view
                    and self.w._current_board_temp_project_id == board['project_id']):
                self.w._show_temporary_project_board(board['project_id'])
        self.updated(job)
        message = f"已加入「{job['board_title']}」看板"
        if self.panel and self.panel.job_id == job['id']:
            self.panel.status.setText(message)
            self.panel.raise_()
        self.w.statusBar().showMessage(message, 12000)

    def confirm_board_archive_on_exit(self):
        if self.board_exit_prompt_active:
            return False
        if self.board_write_pending:
            self.w.statusBar().showMessage('图片正在加入看板，请稍后再退出。', 5000)
            return False
        pending = self.repo.pending_board_images()
        if not pending:
            return True
        self.board_exit_prompt_active = True
        try:
            dialog = QMessageBox(self.w)
            dialog.setWindowTitle('归档看板生成图片')
            dialog.setText(f'有 {len(pending)} 张生成图片只保存在看板。')
            dialog.setInformativeText('可将图片归档到文件夹，也可以留在看板，下次打开继续处理。')
            names = dict.fromkeys(item['board_title'] for item in pending if item['board_title'])
            if names:
                dialog.setDetailedText('\n'.join(names))
            temporary = dialog.addButton('存到暂时收藏', QMessageBox.ButtonRole.AcceptRole)
            choose = dialog.addButton('选择其他文件夹…', QMessageBox.ButtonRole.ActionRole)
            keep = dialog.addButton('保留在看板并退出', QMessageBox.ButtonRole.DestructiveRole)
            cancel = dialog.addButton('取消退出', QMessageBox.ButtonRole.RejectRole)
            dialog.setEscapeButton(cancel)
            dialog.setDefaultButton(temporary)
            dialog.exec()
            clicked = dialog.clickedButton()
            if clicked is keep:
                return True
            collection_id = None
            if clicked is temporary:
                collection_id = self.w._ensure_temporary_import_collection()
                if collection_id is None:
                    raise ValueError('无法创建暂时收藏的保存位置。')
                directory = self.w._collection_import_directory(collection_id)
            elif clicked is choose:
                directory = QFileDialog.getExistingDirectory(self.w, '选择看板图片归档文件夹', str(Path.home()/'Pictures'))
                if not directory:
                    return False
            else:
                return False
            for item in pending:
                self.repo.archive_board_image(item['id'], directory, collection_id)
            return True
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.w.image_upscaler.refresh_exported_library()
            QMessageBox.warning(self.w, '归档未完成', f'{exc}\n尚未归档的图片仍保存在看板。')
            return False
        finally:
            self.board_exit_prompt_active = False

    def close(self):
        self.timer.stop()
        self.live_preview.close()
        if self.panel:
            self.panel.close()
