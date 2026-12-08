from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QHeaderView, QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from eidory.core.metadata_store import TEMPORARY_IMPORT_COLLECTION_NAME
from eidory.models.image_item import CollectionItem


def collection_display_name(folder: CollectionItem) -> str:
    if folder.parent_id is None and folder.name == TEMPORARY_IMPORT_COLLECTION_NAME:
        return "暂时收藏"
    return folder.name


class CollectionPickerDialog(QDialog):
    def __init__(
        self,
        parent,
        rows: Sequence[tuple[CollectionItem, int]],
        *,
        title: str,
        instruction: str,
        selectable_ids: Collection[int] | None = None,
        initial_id: int | None = None,
        default_label: str | None = None,
        checkable: bool = False,
        reveal_ids: Collection[int] = (),
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(460, 420)
        self.checkable = checkable
        self.items: dict[int, QTreeWidgetItem] = {}
        layout = QVBoxLayout(self)
        label = QLabel(instruction)
        label.setWordWrap(True)
        layout.addWidget(label)

        self.tree = QTreeWidget()
        self.tree.setAccessibleName("图库文件夹树")
        self.tree.setHeaderLabels(["文件夹", "张"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setMinimumHeight(260)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.tree, 1)

        default_item = None
        if default_label is not None:
            default_item = QTreeWidgetItem([default_label])
            self.tree.addTopLevelItem(default_item)

        children = defaultdict(list)
        for folder, count in rows:
            children[folder.parent_id].append((folder, count))
        children[None].sort(key=lambda row: row[0].name == TEMPORARY_IMPORT_COLLECTION_NAME)

        def add_children(parent_item: QTreeWidgetItem, parent_id: int | None, path: str) -> None:
            for folder, count in children.get(parent_id, ()):
                name = collection_display_name(folder)
                full_path = f"{path} / {name}" if path else name
                item = QTreeWidgetItem([name, str(count)])
                item.setToolTip(0, full_path)
                item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                selectable = selectable_ids is None or folder.id in selectable_ids
                if selectable:
                    item.setData(0, Qt.ItemDataRole.UserRole, folder.id)
                    self.items[folder.id] = item
                    if checkable:
                        item.setCheckState(0, Qt.CheckState.Unchecked)
                else:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                add_children(item, folder.id, full_path)
                if selectable or item.childCount():
                    parent_item.addChild(item)

        add_children(self.tree.invisibleRootItem(), None, "")
        self.tree.collapseAll()
        for folder_id in reveal_ids:
            self._expand_parents(self.items.get(folder_id))
        initial = self.items.get(initial_id, default_item)
        if initial is not None:
            self._expand_parents(initial)
            self.tree.setCurrentItem(initial)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.confirm.setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.default_item = default_item
        if checkable:
            self.tree.itemChanged.connect(self._update_confirm)
        else:
            self.tree.currentItemChanged.connect(self._update_confirm)
            self.tree.itemDoubleClicked.connect(self._accept_leaf)
        self._update_confirm()
        self.tree.setFocus()

    @staticmethod
    def _expand_parents(item: QTreeWidgetItem | None) -> None:
        while item is not None and (item := item.parent()) is not None:
            item.setExpanded(True)

    def selected_id(self) -> int | None:
        item = self.tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None

    def checked_ids(self) -> list[int]:
        return sorted(folder_id for folder_id, item in self.items.items() if item.checkState(0) == Qt.CheckState.Checked)

    def _update_confirm(self, *_args) -> None:
        if self.checkable:
            valid = bool(self.checked_ids())
        else:
            item = self.tree.currentItem()
            valid = self.selected_id() is not None or (item is not None and item is self.default_item)
        self.confirm.setEnabled(valid)

    def _accept_selection(self) -> None:
        if self.confirm.isEnabled():
            self.accept()

    def _accept_leaf(self, item: QTreeWidgetItem, _column: int) -> None:
        if item.childCount() == 0:
            self._accept_selection()
