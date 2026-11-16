from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QPoint, QSize, QUrl, Qt
from PySide6.QtGui import QColor, QImage, QPixmap, QResizeEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from eidory.models import ImageItem
from eidory.ui.collection_tree import IMAGE_IDS_MIME, CollectionTreeWidget
from eidory.ui.justified_image_grid import JustifiedImageGridView


class JustifiedImageGridSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_multi_selection_tracks_selected_image_ids(self) -> None:
        grid = JustifiedImageGridView()
        grid.set_images([self._image(1), self._image(2), self._image(3)])

        grid._select_single(0)
        self.assertEqual(grid.selected_image_ids(), [1])
        self.assertEqual(grid.current_image().id, 1)

        grid._toggle_index(2)
        self.assertEqual(grid.selected_image_ids(), [1, 3])
        self.assertEqual(grid.current_image().id, 3)

        grid._select_range(1, additive=False)
        self.assertEqual(grid.selected_image_ids(), [2, 3])
        self.assertEqual(grid.current_image().id, 2)

        grid.select_image_id(1)
        self.assertEqual(grid.selected_image_ids(), [1])

    def test_set_images_preserves_selection_by_image_id(self) -> None:
        grid = JustifiedImageGridView()
        grid.set_images([self._image(1), self._image(2), self._image(3)])
        grid._select_single(1)

        grid.set_images([
            self._image(4),
            self._image(2, width=1920, height=1080),
            self._image(1),
        ])

        self.assertEqual(grid.selected_image_ids(), [2])
        self.assertEqual(grid.current_image().id, 2)
        self.assertEqual(grid.current_image().width, 1920)

    def test_set_images_drops_selection_when_image_is_absent(self) -> None:
        grid = JustifiedImageGridView()
        grid.set_images([self._image(1), self._image(2)])
        grid._select_single(1)

        grid.set_images([self._image(3)])

        self.assertEqual(grid.selected_image_ids(), [])
        self.assertIsNone(grid.current_image())

    def test_selected_file_urls_support_external_drag_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            existing_path = Path(tmp) / "existing.jpg"
            existing_path.write_bytes(b"image")
            missing_path = Path(tmp) / "missing.jpg"
            grid = JustifiedImageGridView()
            grid.set_images([
                self._image(1, file_path=str(existing_path)),
                self._image(2, file_path=str(missing_path)),
                self._image(3, file_path=str(Path(tmp) / "missing-flag.jpg"), is_missing=True),
            ])
            grid._select_single(0)
            grid._toggle_index(1)
            grid._toggle_index(2)

            urls = grid._selected_file_urls()

            self.assertEqual([url.toLocalFile() for url in urls], [str(existing_path)])

    def test_internal_image_drag_is_not_treated_as_external_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing.jpg"
            path.write_bytes(b"image")
            mime = QMimeData()
            mime.setData(IMAGE_IDS_MIME, CollectionTreeWidget.encode_image_ids([1]))
            mime.setUrls([QUrl.fromLocalFile(str(path))])

            self.assertFalse(JustifiedImageGridView._supports_external_import_drop(mime))

    def test_press_keeps_multiple_images_until_an_ordinary_click_finishes(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90)
        grid.resize(600, 400)
        grid.set_images([self._image(1), self._image(2), self._image(3)])
        grid._select_single(0)
        grid._toggle_index(2)
        point = grid._rects[0].center()
        grid._handle_left_press(point, Qt.KeyboardModifier.NoModifier)
        self.assertEqual(grid.selected_image_ids(), [1, 3])
        grid._handle_left_release(point)
        self.assertEqual(grid.selected_image_ids(), [1])

    def test_multifile_drag_keeps_all_urls_and_selection_after_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'image-{i}.png' for i in range(3)]
            for path in paths:
                image = QImage(8, 8, QImage.Format.Format_RGB32)
                image.fill(QColor('blue'))
                image.save(str(path))
            grid = JustifiedImageGridView(thumbnail_size=90)
            grid.resize(600, 400)
            grid.set_images([self._image(i+1, file_path=str(p)) for i, p in enumerate(paths)])
            grid._select_single(0)
            grid._toggle_index(2)
            point = grid._rects[0].center()
            grid._handle_left_press(point, Qt.KeyboardModifier.NoModifier)
            with patch('eidory.ui.justified_image_grid.QDrag') as drag_type:
                drag_type.return_value.exec.return_value = Qt.DropAction.CopyAction
                grid._handle_mouse_move(point + QPoint(40, 0), Qt.MouseButton.LeftButton)
                mime = drag_type.return_value.setMimeData.call_args.args[0]
                self.assertEqual([u.toLocalFile() for u in mime.urls()], [str(paths[0]), str(paths[2])])
                self.assertTrue(mime.hasFormat(IMAGE_IDS_MIME))
                drag_type.return_value.exec.assert_called_once_with(Qt.DropAction.CopyAction, Qt.DropAction.CopyAction)
            grid._handle_left_release(point)
            self.assertEqual(grid.selected_image_ids(), [1, 3])

    def test_modifier_click_still_toggles_without_deferred_collapse(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90)
        grid.resize(600, 400)
        grid.set_images([self._image(1), self._image(2), self._image(3)])
        grid._select_single(0)
        grid._toggle_index(2)
        point = grid._rects[2].center()
        grid._handle_left_press(point, Qt.KeyboardModifier.ControlModifier)
        grid._handle_left_release(point)
        self.assertEqual(grid.selected_image_ids(), [1])

    def test_hit_testing_uses_row_ranges_after_layout(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.show()
        self.app.processEvents()
        grid.set_images([
            self._image(image_id, width=160 + image_id % 5 * 20, height=90)
            for image_id in range(1, 220)
        ])

        self.assertGreater(len(grid._row_ranges), 1)
        for _row_top, _row_bottom, row_start, _row_end in grid._row_ranges[:5]:
            rect = grid._rects[row_start]
            point = QPoint(rect.center().x(), rect.center().y() - grid.verticalScrollBar().value())
            self.assertEqual(grid._index_at(point), row_start)

        grid.verticalScrollBar().setValue(grid.verticalScrollBar().maximum())
        self.app.processEvents()
        _row_top, _row_bottom, row_start, _row_end = grid._row_ranges[-1]
        last_rect = grid._rects[row_start]
        visible_point = QPoint(
            last_rect.center().x(),
            last_rect.center().y() - grid.verticalScrollBar().value(),
        )
        self.assertEqual(grid._index_at(visible_point), row_start)

    def test_missing_thumbnail_fallback_is_decoded_at_bounded_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "large.jpg"
            pixmap = QPixmap(1200, 420)
            pixmap.fill(QColor("#667788"))
            self.assertTrue(pixmap.save(str(image_path)))

            grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
            loaded = grid._pixmap_for(self._image(1, file_path=str(image_path), width=1200, height=420))

            self.assertFalse(loaded.isNull())
            self.assertLessEqual(max(loaded.width(), loaded.height()), 270)

    def test_set_images_skips_layout_rebuild_when_layout_keys_are_unchanged(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        image = self._image(1, width=120, height=80, file_path="/tmp/first.jpg")
        grid.set_images([image])
        calls: list[bool] = []

        def rebuild_layout() -> None:
            calls.append(True)

        grid._rebuild_layout = rebuild_layout  # type: ignore[method-assign]

        grid.set_images([image], badges_by_image_id={1: ["重复候选"]})

        self.assertEqual(calls, [])

    def test_set_images_does_not_decode_dimensionless_images_during_layout(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        image = self._image(1, width=None, height=None, file_path="/tmp/first.jpg")

        with patch.object(grid, "_load_scaled_pixmap", side_effect=AssertionError("layout decoded image")):
            grid.set_images([image])

        self.assertEqual(len(grid._rects), 1)

    def test_pixmap_cache_key_uses_image_metadata_without_filesystem_stat(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        image = self._image(1, file_path="/definitely/missing.jpg")

        with patch.object(Path, "stat", side_effect=AssertionError("stat should not run")):
            key = grid._pixmap_cache_key(image, image.file_path)

        self.assertEqual(key, (image.file_path, image.modified_time_ns, image.file_size, 270))

    def test_async_pixmap_loaded_coalesces_viewport_updates(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)

        with patch.object(grid.viewport(), "update") as update:
            grid._schedule_viewport_update()
            grid._schedule_viewport_update()
            self.app.processEvents()

        self.assertEqual(update.call_count, 1)

    def test_scroll_repaints_are_coalesced(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.show()
        self.app.processEvents()
        grid.set_images([self._image(image_id) for image_id in range(1, 120)])
        grid.verticalScrollBar().setRange(0, 2000)

        with patch.object(grid.viewport(), "update") as update:
            grid.verticalScrollBar().setValue(120)
            grid.verticalScrollBar().setValue(260)
            grid.verticalScrollBar().setValue(420)
            self.app.processEvents()

        self.assertEqual(update.call_count, 1)

    def test_height_only_resize_updates_scrollbar_without_full_layout_rebuild(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.show()
        self.app.processEvents()
        grid.set_images([self._image(image_id) for image_id in range(1, 80)])
        grid._layout_viewport_width = grid.viewport().width()

        with patch.object(grid, "_rebuild_layout") as rebuild_layout:
            event = QResizeEvent(QSize(grid.width(), grid.height() + 80), QSize(grid.width(), grid.height()))
            grid.resizeEvent(event)

        rebuild_layout.assert_not_called()

    def test_width_resize_layout_rebuilds_are_debounced(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.show()
        self.app.processEvents()
        grid.set_images([self._image(image_id) for image_id in range(1, 80)])

        with patch.object(grid, "_rebuild_layout", wraps=grid._rebuild_layout) as rebuild_layout:
            for width in range(370, 471, 10):
                grid.resize(width, 240)

            self.assertEqual(rebuild_layout.call_count, 0)
            QTest.qWait(grid._resize_layout_timer.interval() + 20)

        self.assertEqual(rebuild_layout.call_count, 1)
        self.assertEqual(grid._layout_viewport_width, grid.viewport().width())

    def test_same_thumbnail_size_does_not_rebuild_layout(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)

        with patch.object(grid, "_rebuild_layout") as rebuild_layout:
            grid.set_thumbnail_size(90)

        rebuild_layout.assert_not_called()

    def test_debounced_resize_paints_the_new_layout(self) -> None:
        class PaintTrackingGrid(JustifiedImageGridView):
            last_painted_width = -1

            def paintEvent(self, event):
                self.last_painted_width = self._layout_viewport_width
                super().paintEvent(event)

        grid = PaintTrackingGrid(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.set_images([self._image(image_id) for image_id in range(1, 80)])
        grid.show()
        try:
            QTest.qWait(grid._resize_layout_timer.interval() + 50)
            for width in (700, 420):
                grid.resize(width, 240)
                QTest.qWait(grid._resize_layout_timer.interval() + 50)
                self.assertEqual(grid.last_painted_width, grid.viewport().width())
        finally:
            grid.close()

    def test_set_images_clears_stale_pending_pixmap_loads_when_layout_changes(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        stale_key = ("/tmp/stale.jpg", 1, 100, 270)
        grid._pending_pixmap_loads.add(stale_key)
        grid._loaded_pixmap_results[stale_key] = QImage(4, 4, QImage.Format.Format_RGB32)
        first = self._image(1, file_path="/tmp/first.jpg")
        second = self._image(2, file_path="/tmp/second.jpg")

        grid.set_images([first])
        self.assertNotIn(stale_key, grid._pending_pixmap_loads)
        self.assertNotIn(stale_key, grid._loaded_pixmap_results)
        grid._pending_pixmap_loads.add(stale_key)

        grid.set_images([first])
        self.assertIn(stale_key, grid._pending_pixmap_loads)

        grid.set_images([second])
        self.assertNotIn(stale_key, grid._pending_pixmap_loads)

    def test_async_pixmap_loaded_flushes_to_cache_in_batches(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid._loaded_pixmap_flush_batch_size = 2
        image = QImage(12, 12, QImage.Format.Format_RGB32)
        image.fill(QColor("#336699"))
        keys = [(f"/tmp/{index}.jpg", index, 100, 270) for index in range(5)]

        for key in keys:
            grid._handle_async_pixmap_loaded(key, image)

        grid._flush_loaded_pixmap_results()

        self.assertEqual(len(grid._pixmap_cache), 2)
        self.assertEqual(len(grid._loaded_pixmap_results), 3)

    def test_async_pixmap_request_uses_known_original_without_scanning_images(self) -> None:
        class NoScanList(list):
            def __iter__(self):
                raise AssertionError("Thumbnail requests must not scan the image wall")

        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid._images = NoScanList()
        original = self._image(1, file_path="/tmp/original.jpg")
        thumbnail = replace(original, thumbnail_path="/tmp/thumbnail.jpg")
        with patch.object(grid._image_loader, "request") as request:
            grid._pixmap_for(thumbnail, schedule_load=True)
            self.assertEqual(request.call_args.args[1], ["/tmp/thumbnail.jpg", "/tmp/original.jpg"])
            grid._pixmap_for(original, schedule_load=True)
            self.assertEqual(request.call_args.args[1], ["/tmp/original.jpg"])

    def test_decoded_pixmap_waiting_for_flush_is_not_requested_again(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        item = self._image(1)
        decoded = QImage(12, 12, QImage.Format.Format_RGB32)
        decoded.fill(QColor("#336699"))
        with patch.object(grid._image_loader, "request") as request, patch.object(grid, "_schedule_loaded_pixmap_flush"):
            grid._pixmap_for(item, schedule_load=True)
            token = request.call_args.args[0]
            grid._handle_current_pixmap_loaded(token, decoded, item.file_path)
            for _ in range(3):
                grid._pixmap_for(item, schedule_load=True)
            self.assertEqual(request.call_count, 1)
            grid._flush_loaded_pixmap_results()
            self.assertFalse(grid._pixmap_for(item, schedule_load=True).isNull())
            self.assertEqual(request.call_count, 1)

            grid._pixmap_cache.clear()
            grid._reset_image_requests()
            grid._pixmap_for(item, schedule_load=True)
            self.assertEqual(request.call_count, 2)

    def test_thumbnail_size_change_clears_stale_pending_pixmap_loads(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        stale_key = ("/tmp/stale.jpg", 1, 100, 270)
        grid._pending_pixmap_loads.add(stale_key)
        grid._loaded_pixmap_results[stale_key] = QImage(4, 4, QImage.Format.Format_RGB32)

        grid.set_thumbnail_size(160)

        self.assertEqual(grid._pending_pixmap_loads, set())
        self.assertEqual(grid._loaded_pixmap_results, {})

    def test_single_selection_repaints_only_changed_indexes(self) -> None:
        grid = JustifiedImageGridView(thumbnail_size=90, spacing=4)
        grid.resize(360, 240)
        grid.show()
        self.app.processEvents()
        grid.set_images([self._image(1), self._image(2), self._image(3)])
        grid._select_single(0)

        with patch.object(grid, "_update_selection_indexes") as update_selection_indexes:
            grid._select_single(2)

        update_selection_indexes.assert_called_once_with({0, 2})

    @staticmethod
    def _image(
        image_id: int,
        *,
        width: int | None = 100,
        height: int | None = 100,
        file_path: str | None = None,
        is_missing: bool = False,
    ) -> ImageItem:
        path = file_path or f"/tmp/{image_id}.jpg"
        return ImageItem(
            id=image_id,
            folder_id=1,
            file_path=path,
            file_name=Path(path).name,
            file_ext=".jpg",
            file_size=100,
            width=width,
            height=height,
            created_at=None,
            modified_at=None,
            modified_time_ns=image_id,
            imported_at="2026-01-01T00:00:00+00:00",
            last_seen_at="2026-01-01T00:00:00+00:00",
            thumbnail_path=None,
            thumbnail_status="pending",
            embedding_status="pending",
            is_missing=is_missing,
            is_favorite=False,
            note=None,
        )


if __name__ == "__main__":
    unittest.main()
