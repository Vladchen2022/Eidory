from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from eidory.ui.justified_image_grid import JustifiedImageGridView


class RecycleBinPage(QWidget):
    restoreRequested = Signal(object)
    restoreReplacementRequested = Signal(int)
    deleteRequested = Signal(object)

    def __init__(self, thumbnail_size: int):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.count_label = QLabel()
        self.restore_button = QPushButton()
        self.delete_button = QPushButton()
        self.empty_button = QPushButton()
        header.addWidget(self.count_label, 1)
        header.addWidget(self.restore_button)
        header.addWidget(self.delete_button)
        header.addWidget(self.empty_button)
        layout.addLayout(header)
        self.grid = JustifiedImageGridView(thumbnail_size=thumbnail_size, allow_file_operations=False)
        layout.addWidget(self.grid, 1)
        self.empty_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty_label, 1)
        self.grid.selectionSetChanged.connect(self._update_buttons)
        self.grid.imageContextMenuRequested.connect(self._show_context_menu)
        self.restore_button.clicked.connect(self._restore_selected)
        self.delete_button.clicked.connect(self._delete_selected)
        self.empty_button.clicked.connect(lambda: self.deleteRequested.emit(list(self._ids)))
        self._delete_key = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.grid)
        self._delete_key.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._delete_key.activated.connect(self._delete_selected)
        self._ids = ()
        self.set_language("zh")
        self.set_images([])

    def set_language(self, language: str) -> None:
        self._english = language == "en"
        self.restore_button.setText("Put Back" if self._english else "放回原处")
        self.delete_button.setText("Delete Permanently" if self._english else "永久删除")
        self.empty_button.setText("Empty Recycle Bin" if self._english else "清空回收站")
        self.empty_label.setText("Recycle Bin is empty" if self._english else "回收站为空")
        self.grid.setAccessibleName("Recycle Bin images" if self._english else "回收站图片墙")
        self._update_buttons()

    def set_images(self, images) -> None:
        selected = self.grid.selected_image_ids()
        self._ids = tuple(image.id for image in images)
        label = 'Before AI replacement' if self._english else 'AI 替换前'
        badges = {image.id: [label] for image in images if image.id < 0}
        self.grid.set_images(images, selected_image_ids=selected, badges_by_image_id=badges)
        self.grid.setVisible(bool(images))
        self.empty_label.setVisible(not images)
        self._update_buttons()

    def _update_buttons(self, *_args) -> None:
        selected_ids = self.grid.selected_image_ids()
        selected = len(selected_ids)
        total = len(self._ids)
        self.restore_button.setEnabled(bool(selected_ids) and all(image_id > 0 for image_id in selected_ids))
        self.delete_button.setEnabled(selected > 0)
        self.empty_button.setEnabled(total > 0)
        self.count_label.setText(
            f"Recycle Bin · {total} items · {selected} selected" if self._english
            else f"回收站 · {total} 项 · 已选 {selected} 项"
        )

    def _restore_selected(self) -> None:
        ids = self.grid.selected_image_ids()
        if ids and all(image_id > 0 for image_id in ids):
            self.restoreRequested.emit(ids)

    def _delete_selected(self) -> None:
        ids = self.grid.selected_image_ids()
        if ids:
            self.deleteRequested.emit(ids)

    def _show_context_menu(self, image, position) -> None:
        if image is None:
            return
        menu = QMenu(self)
        if image.id < 0:
            menu.addAction('Replace with Original…' if self._english else '替换回原图…',
                           lambda: self.restoreReplacementRequested.emit(image.id))
        elif self.restore_button.isEnabled():
            menu.addAction(self.restore_button.text(), self._restore_selected)
        menu.addAction(self.delete_button.text(), self._delete_selected)
        menu.exec(position)
