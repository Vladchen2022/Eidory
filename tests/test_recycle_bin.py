from pathlib import Path
import time
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from eidory.core.metadata_store import MetadataStore
from eidory.core.image_upscale import ImageReplacement, digest
from eidory.core.recycle_bin import RecycleBin
from eidory.config import AppPaths
from eidory.ui.main_window import MainWindow


def add_image(store, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / name
    Image.new("RGB", (48, 36), "blue").save(source)
    stat = source.stat()
    image_id, _ = store.upsert_image(
        folder_id=store.add_folder(str(directory)),
        file_path=str(source), file_size=stat.st_size, width=48, height=36,
        modified_time_ns=stat.st_mtime_ns, created_time_ns=None,
    )
    return store.get_image(image_id)


def library(tmp_path):
    paths = AppPaths(
        data_dir=tmp_path / "data", thumbnail_dir=tmp_path / "data" / "thumbnails",
        database_path=tmp_path / "data" / "eidory.sqlite3", log_dir=tmp_path / "data" / "logs",
    )
    paths.ensure()
    store = MetadataStore(paths.database_path)
    store.initialize()
    return paths, store


def test_put_back_preserves_id_metadata_and_deleted_folder(tmp_path):
    paths, store = library(tmp_path)
    image = add_image(store, tmp_path / "media", "test.png")
    collection = store.ensure_collection_path(["Reference", "Location"])
    store.assign_images_to_collection([image.id], collection)
    store.add_tags_to_images([image.id], ["mine"])
    store.update_favorite(image.id, True)
    store.add_temporary_favorites([image.id])
    store.update_note(image.id, "original note")
    store.upsert_embedding_success(
        image_id=image.id, model_name="fake", model_revision="v1",
        vector=np.array([0.5, 0.25], dtype=np.float32),
    )
    with store.connect() as conn:
        conn.execute(
            """INSERT INTO ai_vision_tags(image_id, analysis_type, provider_name, model_name,
                prompt_version, status, scene_location, created_at, updated_at)
                VALUES (?, 'scene', 'demo', 'vision', '1', 'ready', 'indoor', 'date', 'date')""",
            (image.id,),
        )
    expected = store.snapshot_images_for_restore([image.id])
    _, removed, _ = store.delete_collection(collection, recycle_batch=uuid4().hex)
    assert removed == 1
    assert store.list_images() == []
    assert store.get_image(image.id) is None
    assert Path(image.file_path).exists()
    signature = Path(image.file_path).stat()
    _, state = store.upsert_image(
        folder_id=store.add_folder(str(Path(image.file_path).parent)), file_path=image.file_path,
        file_size=signature.st_size, width=48, height=36,
        modified_time_ns=signature.st_mtime_ns, created_time_ns=None,
    )
    assert state == "trashed"

    reopened = MetadataStore(paths.database_path)
    reopened.initialize()
    assert reopened.count_trash() == 1
    assert [item.id for item in reopened.trash_images_for_display()] == [image.id]
    result = RecycleBin(reopened, paths.data_dir, paths.thumbnail_dir).restore([image.id])
    assert result.errors == []
    assert result.image_ids == [image.id]
    assert reopened.count_trash() == 0
    restored = reopened.snapshot_images_for_restore([image.id])
    for table in ["embeddings", "ai_vision_tags", "image_collections", "image_tags", "collections", "temporary_favorites"]:
        assert restored[table] == expected[table]
    assert reopened.get_image(image.id).note == "original note"
    assert reopened.get_image(image.id).is_favorite


def test_source_recycle_partial_purge_leaves_other_items_recoverable(tmp_path):
    paths, store = library(tmp_path)
    first = add_image(store, tmp_path / "media", "first.png")
    second = add_image(store, tmp_path / "media", "second.png")
    thumbnail = paths.thumbnail_dir / "first.webp"
    Image.new("RGB", (32, 24), "red").save(thumbnail)
    store.update_thumbnail(first.id, str(thumbnail), "ready")
    service = RecycleBin(store, paths.data_dir, paths.thumbnail_dir)
    contents = Path(second.file_path).read_bytes()
    moved = service.move([first, second], move_source=True, batch_id=uuid4().hex)
    assert moved.errors == []
    assert moved.image_ids == [first.id, second.id]
    assert not Path(first.file_path).exists()
    assert not Path(second.file_path).exists()
    copies = {image.id: Path(image.file_path) for image in store.trash_images_for_display()}
    assert all(path.is_file() for path in copies.values())
    assert str(thumbnail) in store.thumbnail_paths_in_use()

    purged = service.purge([first.id])
    assert purged.errors == []
    assert purged.image_ids == [first.id]
    assert service.restore([first.id]).image_ids == []
    assert not copies[first.id].exists()
    assert not thumbnail.exists()
    assert copies[second.id].exists()
    assert service.restore([second.id]).image_ids == [second.id]
    assert Path(second.file_path).read_bytes() == contents
    assert not copies[second.id].exists()


def test_recycle_wall_has_only_manage_actions(tmp_path):
    app = QApplication.instance() or QApplication([])
    paths, store = library(tmp_path)
    first = add_image(store, tmp_path / "media", "first.png")
    second = add_image(store, tmp_path / "media", "second.png")
    window = MainWindow(paths=paths, store=store)
    try:
        window.show()
        app.processEvents()
        assert window._remove_images_from_library_with_undo([first, second], undo_label="test") == 2
        row = window.collection_tree.topLevelItem(window.collection_tree.topLevelItemCount() - 1)
        assert row.text(0) == "回收站"
        assert row.text(1) == "2"
        window.collection_tree.setCurrentItem(row)
        app.processEvents()
        assert window.center_result_stack.currentWidget() is window.recycle_page
        assert window.filter_panel.isHidden()
        assert window.root_splitter.widget(2).isHidden()
        assert not window.recycle_page.grid.acceptDrops()
        assert window._selected_grid_images() == []
        assert {image.id for image in window.recycle_page.grid.images()} == {first.id, second.id}

        window.recycle_page.grid.select_image_ids([first.id])
        window.recycle_page.restore_button.click()
        assert store.get_image(first.id) is not None
        assert [image.id for image in window.recycle_page.grid.images()] == [second.id]

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            window.recycle_page.empty_button.click()
        assert store.count_trash() == 1
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window.recycle_page.empty_button.click()
        assert store.count_trash() == 0
        assert store.get_image(second.id) is None
        assert Path(second.file_path).exists()
        assert not window.recycle_page.empty_button.isEnabled()

        window.collection_tree.setCurrentItem(window.collection_tree.topLevelItem(0))
        assert not window._in_recycle_bin()
        assert not window.filter_panel.isHidden()
    finally:
        window.close()
        deadline = time.monotonic() + 5
        while not window._shutdown_ready and time.monotonic() < deadline:
            app.processEvents()
        assert window._shutdown_ready


def test_replacing_original_from_recycle_bin_requires_confirmation(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    paths, store = library(tmp_path)
    image = add_image(store, tmp_path / 'media', 'original.png')
    original = Path(image.file_path).read_bytes()
    candidate = tmp_path / 'result.png'
    Image.new('RGB', (96, 72), 'green').save(candidate)
    replacement = ImageReplacement(store, paths)
    replacement._apply(image.id, candidate, digest(image.file_path), kind='ai_upscale')
    approved = Path(image.file_path).read_bytes()
    archived, = store.trash_images_for_display()
    window = MainWindow(paths=paths, store=store)
    warnings = []
    monkeypatch.setattr(window, '_show_recycle_issues', lambda title, errors: warnings.extend(errors))
    try:
        window.show()
        row = window.collection_tree.topLevelItem(window.collection_tree.topLevelItemCount() - 1)
        window.collection_tree.setCurrentItem(row)
        assert window._in_recycle_bin()
        window.recycle_page.grid.select_image_ids([archived.id])
        assert not window.recycle_page.restore_button.isEnabled()
        assert not window.undo_removal_action.isEnabled()

        class SelectingMenu(QMenu):
            def exec(self, _position):
                action = next(action for action in self.actions() if action.text() == '替换回原图…')
                action.trigger()

        monkeypatch.setattr('eidory.ui.recycle_bin.QMenu', SelectingMenu)
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.No) as confirmation:
            window.recycle_page._show_context_menu(archived, QPoint())
            assert confirmation.call_args.args[-1] == QMessageBox.StandardButton.No
        assert Path(image.file_path).read_bytes() == approved
        assert store.count_trash() == 1

        with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
            window.recycle_page._show_context_menu(archived, QPoint())
        deadline = time.monotonic() + 5
        while window.recycle_page.grid.images() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert warnings == []
        assert window.recycle_page.grid.images() == []
        assert Path(image.file_path).read_bytes() == original
        assert not Path(archived.file_path).exists()
        assert store.get_image(image.id).width == 48
    finally:
        window.close()
        deadline = time.monotonic() + 5
        while not window._shutdown_ready and time.monotonic() < deadline:
            app.processEvents()
        assert window._shutdown_ready
