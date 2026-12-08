from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QPoint, QThreadPool, QTimer, Qt
from PySide6.QtGui import QAction
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QLabel, QPushButton, QStyle, QStyleOptionSlider, QTreeWidget

from eidory.config import AppPaths
from eidory.core.filter_engine import FilterEngine, rethreshold_result
from eidory.core.metadata_store import MetadataStore, TEMPORARY_FAVORITES_FILTER
from eidory.core.scanner import ImageScanner
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.core.thumbnailer import Thumbnailer
from eidory.ui.filter_panel import FilterConditionEditor
from eidory.ui.main_window import MainWindow
from eidory.ui.accessibility import disable_qt_accessibility


@pytest.fixture(scope="session")
def app():
    disable_qt_accessibility()
    app = QApplication.instance() or QApplication([])
    disable_qt_accessibility()
    return app


@pytest.fixture
def library(tmp_path):
    paths = AppPaths(tmp_path / "data", tmp_path / "data/thumbs", tmp_path / "data/db.sqlite3", tmp_path / "data/logs")
    paths.ensure()
    store = MetadataStore(paths.database_path)
    store.initialize()
    store.set_setting("ui.file_watch_enabled", "0")
    directory = tmp_path / "images"
    directory.mkdir()
    for name, color in [("red-plane", "red"), ("red-car", "red"), ("blue-plane", "blue"), ("blue-boat", "blue")]:
        Image.new("RGB", (120, 80), color).save(directory / (name + ".png"))
    scan = ImageScanner(store, Thumbnailer(paths.thumbnail_dir)).scan_folder(str(directory))
    images = store.images_by_ids(scan.image_ids)
    return paths, store, images


class FakeSearch:
    def __init__(self, images):
        self.images = images
        self.scopes = []

    def color_search(self, rgb, **kwargs):
        self.scopes.append(set(kwargs["allowed_image_ids"]))
        images = [replace(im, score=.9 if im.file_name.startswith("red") else .1) for im in self.images if im.id in kwargs["allowed_image_ids"]]
        return SimpleNamespace(images=images, searchable_count=len(images), indexed_count=len(images), candidate_limit=len(images))

    def semantic_search(self, text, **kwargs):
        self.scopes.append(set(kwargs["allowed_image_ids"]))
        scores = {"red-plane.png": .9, "red-car.png": .7, "blue-plane.png": .6, "blue-boat.png": .2}
        images = [replace(im, score=scores[im.file_name]) for im in self.images if im.id in kwargs["allowed_image_ids"]]
        return SimpleNamespace(images=images, searchable_count=len(images), candidate_limit=len(images))


@pytest.fixture
def window(app, library):
    paths, store, images = library
    w = MainWindow(paths=paths, store=store)
    w.search_service = FakeSearch(images)
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    with patch.object(w, "_start_background_task", side_effect=lambda target, **kw: target()):
        yield w
    w.close()
    for pool in w.findChildren(QThreadPool):
        pool.clear()
        assert pool.waitForDone(3000)
    # Keep QObject roots alive for the QApplication lifetime. PySide 6.11 can
    # crash in its item-wrapper cleanup when these windows are repeatedly
    # deleted while pytest still holds references to their child widgets.
    if not hasattr(app, "_filter_test_windows"):
        app._filter_test_windows = []
    app._filter_test_windows.append(w)
    app.processEvents()


def visible_names(result):
    return {im.file_name for im in result.images if im.id not in result.excluded_image_ids}


def test_context_similarity_search_replaces_filters_and_uses_similarity_order(window):
    w = window
    by_name = {image.file_name: image for image in w.search_service.images}
    reference = by_name["red-plane.png"]
    first, second = by_name["red-car.png"], by_name["blue-boat.png"]
    old_scope = {"kind": "snapshot", "image_ids": [reference.id], "label": "之前的结果"}
    old_plan = FilterPlan(quick_include=SearchFilter("semantic", "有字幕的影片截图", 84))
    w.filter_workflow.scope = old_scope
    w.filter_workflow.apply(old_plan)
    w._poll_events()
    w._set_combo_to_data(w.sort_combo, "name")
    w._set_combo_to_data(w.sort_order_combo, "asc")
    w.workflow_upgrade.request_toolbar_sort()
    w.grid_view.select_image_id(reference.id)

    matches = [replace(first, score=.92), replace(second, score=.88), replace(by_name['blue-plane.png'], score=.60)]
    with (
        patch.object(w, "_similar_image_blocking_reason", return_value=None),
        patch.object(w.search_service, "similar_image_search", create=True, return_value=SimpleNamespace(
            images=matches, searchable_count=3, candidate_limit=3,
        )) as similar,
        patch.object(w.search_service, "semantic_search", wraps=w.search_service.semantic_search) as semantic,
    ):
        menu = w._build_grid_context_menu(selected_images=[reference], context_image=reference)
        action = next(action for action in menu.actions() if action.data() == "find_similar")
        with patch.object(w, "_build_grid_context_menu", return_value=SimpleNamespace(exec=lambda _: action)):
            w._show_grid_context_menu(reference, QPoint())
        w._poll_events()
        similar.assert_called_once_with(reference.id, allowed_image_ids={image.id for image in by_name.values()})
        semantic.assert_not_called()

    assert w.filter_workflow.plan() == FilterPlan(include=(FilterGroup((SearchFilter("similar", reference.id, 0),)),))
    assert w.sort_combo.currentText() == "相关度优先"
    assert w.workflow_upgrade.result_mode.isHidden()
    assert [image.id for image in w.grid_view.images()] == [image.id for image in matches]
    assert w.filter_panel.undo_button.text() == "返回原图"

    w.filter_workflow.undo()
    w._poll_events()
    assert w.filter_workflow.plan() == old_plan.with_grouped_quick_filters()
    assert w.filter_workflow.scope == old_scope
    assert w.sort_combo.currentData() == "name"
    assert w.sort_order_combo.currentData() == "asc"
    assert w.grid_view.selected_image_ids() == [reference.id]


def test_return_to_source_restores_library_pages_and_selection(window):
    w = window
    w.page_size = 2
    w.grid_view.set_thumbnail_size(420)
    collection = w.store.create_collection("查找前的文件夹")
    w.store.assign_images_to_collection([im.id for im in w.search_service.images], collection)
    w._refresh_collections()
    w._apply_collection_from_payload(collection)
    w._reload_images()
    assert w.grid_view.rowCount() == 2
    w._load_more()
    original = w.grid_view.images()
    source = original[-1]
    w.grid_view.select_image_id(source.id)
    scrollbar = w.grid_view.verticalScrollBar()
    scroll = scrollbar.value()
    assert scroll > 0

    with patch.object(w.search_service, "similar_image_search", create=True, return_value=SimpleNamespace(
        images=[replace(original[0], score=.95)], searchable_count=3, candidate_limit=3,
    )):
        w._find_similar_to_image(source)
        w._poll_events()
    assert w.grid_view.images()[0].id != source.id
    assert w.filter_panel.undo_button.text() == "返回原图"
    w.filter_panel.undo_button.click()
    QTest.qWait(w.grid_view._scroll_restore_timer.interval() + 40)

    assert w.current_result_mode == "library"
    assert w._selected_collection_id() == collection
    assert [im.id for im in w.grid_view.images()] == [im.id for im in original]
    assert w.grid_view.selected_image_ids() == [source.id]
    assert scrollbar.value() == min(scroll, scrollbar.maximum())


def test_temporary_favorites_and_tags_preserve_gallery_position(window):
    w = window
    w.page_size = 2
    w.grid_view.set_thumbnail_size(420)
    w._reload_images()
    first_page_ids = [image.id for image in w.grid_view.images()]
    assert len(first_page_ids) == 2
    w._load_more()
    loaded_ids = [image.id for image in w.grid_view.images()]
    assert len(loaded_ids) == 4
    image = w.grid_view.images()[-1]
    assert image.id not in first_page_ids
    w.grid_view.select_image_id(image.id)
    scroll_position = w.grid_view.verticalScrollBar().value()
    assert scroll_position > 0
    revision = w.grid_view.content_revision

    collection_id = w.store.create_collection("原文件夹")
    w.store.assign_images_to_collection([image.id], collection_id)
    menu = w._build_grid_context_menu(selected_images=[image], context_image=image)
    action = next(action for action in menu.actions() if action.data() == "add_to_temporary_favorites")
    with patch.object(w, "_build_grid_context_menu", return_value=SimpleNamespace(exec=lambda _: action)):
        w._show_grid_context_menu(image, QPoint())
    assert w.store.image_ids_for_virtual_filter(TEMPORARY_FAVORITES_FILTER) == {image.id}
    assert w._temporary_favorites_item.text(1) == "1"

    w.store.set_image_tags(first_page_ids[0], ["创作可能有用"])
    with patch.object(w, "_refresh_current_results_for_filters") as refresh:
        def apply_and_close(dialog):
            dialog.search_input.setText("创作")
            dialog.search_input.returnPressed.emit()
            assert w.store.get_image_tags(image.id) == ["创作可能有用"]
            return dialog.DialogCode.Rejected

        with patch("eidory.ui.main_window.TagPickerDialog.exec", autospec=True, side_effect=apply_and_close):
            w.detail_add_tag_button.click()
        refresh.assert_not_called()

    assert w.current_offset == len(loaded_ids)
    assert [item.id for item in w.grid_view.images()] == loaded_ids
    assert w.grid_view.selected_image_ids() == [image.id]
    assert w.grid_view.verticalScrollBar().value() == scroll_position
    assert w.grid_view.content_revision == revision
    assert Path(image.file_path).is_file()

    w.filter_workflow.apply(FilterPlan(quick_include=SearchFilter("filename", "red")))
    w._poll_events()
    w.collection_tree.setCurrentItem(w._temporary_favorites_item)
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert not w.workspace_chrome.stage_buttons[3].isVisible()
    assert w.filter_workflow.plan() == FilterPlan()
    assert [item.id for item in w.grid_view.images()] == [image.id]
    w.grid_view.select_image_id(image.id)
    menu = w._build_grid_context_menu(selected_images=[image], context_image=image)
    action = next(action for action in menu.actions() if action.data() == "remove_from_temporary_favorites")
    with patch.object(w, "_build_grid_context_menu", return_value=SimpleNamespace(exec=lambda _: action)):
        w._show_grid_context_menu(image, QPoint())
    assert w._temporary_favorites_item.text(1) == "0"
    assert w.grid_view.images() == []
    assert w.store.get_image(image.id).file_path == image.file_path
    assert w.store.image_ids_for_collection(collection_id) == {image.id}
    assert Path(image.file_path).is_file()


def test_importing_into_temporary_favorites_preserves_storage_and_source(window, tmp_path):
    w = window
    storage_id = w._temporary_import_collection_id()
    assert storage_id is not None
    original = tmp_path / "external.png"
    Image.new("RGB", (20, 20), "green").save(original)
    storage_dir = tmp_path / "Eidory Imports" / "临时文件夹"
    w.collection_tree.setCurrentItem(w._temporary_favorites_item)
    assert w._selected_collection_id() is None
    assert w._selected_import_collection_id() == storage_id
    assert w.open_collection_import_dir_button.isEnabled()

    chosen_labels = []

    def accept_default_destination():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QDialog):
            tree = dialog.findChild(QTreeWidget)
            if tree is not None and tree.currentItem() is not None:
                chosen_labels.append(tree.currentItem().text(0))
            dialog.accept()

    QTimer.singleShot(0, accept_default_destination)
    assert w._select_project_board_drop_collection(original.name) == storage_id
    assert chosen_labels == ["暂时收藏"]

    with patch.object(w, "_collection_import_directory", return_value=storage_dir):
        w._continue_file_import_after_duplicate_resolution(
            [str(original)], collection_id=storage_id, replaced_count=0, skipped_count=0,
        )
        w._poll_events()
    image = w.grid_view.current_image()
    saved_path = storage_dir / original.name
    assert Path(image.file_path) == saved_path
    assert saved_path.read_bytes() == original.read_bytes()
    assert w.store.image_ids_for_collection(storage_id) == {image.id}
    assert w.store.image_ids_for_virtual_filter(TEMPORARY_FAVORITES_FILTER) == {image.id}
    assert w._selected_virtual_filter() == TEMPORARY_FAVORITES_FILTER

    w._edit_temporary_favorites([image], remove=True)
    assert w.grid_view.images() == []
    assert w.store.image_ids_for_collection(storage_id) == {image.id}
    assert saved_path.read_bytes() == original.read_bytes()
    w._enter_image_collection(image)
    assert w._selected_folder_path_prefix() == str(storage_dir)
    assert w.grid_view.current_image().id == image.id

    parent = w.store.create_collection("创作参考")
    first_branch = w.store.create_collection("一般参考", parent)
    second_branch = w.store.create_collection("全局参考", parent)
    target = w.store.create_collection("室外人文", first_branch)
    other = w.store.create_collection("室外人文", second_branch)
    w.store.add_temporary_favorites([image.id])
    w._show_temporary_favorites(reveal_image_id=image.id)

    def select_nested_folder(dialog):
        parent_item = dialog.items[parent]
        child_item = dialog.items[first_branch]
        leaf = dialog.items[target]
        assert not dialog.confirm.isEnabled()
        assert not parent_item.isExpanded() and not child_item.isExpanded()
        assert leaf.parent() is child_item and child_item.parent() is parent_item
        assert dialog.items[other].text(0) == leaf.text(0)
        parent_item.setExpanded(True)
        child_item.setExpanded(True)
        dialog.tree.setCurrentItem(leaf)
        dialog.confirm.click()
        return dialog.result()

    with patch("eidory.ui.collection_picker.CollectionPickerDialog.exec", new=select_nested_folder):
        w._add_selection_to_collection_dialog()
    assert w.store.image_ids_for_collection(target) == {image.id}
    assert w.store.image_ids_for_collection(other) == set()
    assert w._selected_virtual_filter() == TEMPORARY_FAVORITES_FILTER
    assert [item.id for item in w.grid_view.images()] == [image.id]

    w.grid_view.select_image_id(image.id)
    w._show_image_details(image)
    assert w.delete_source_button.text() == "从暂时收藏移除"
    with patch.object(w, "_ask_delete_or_remove_mode") as ask_delete:
        w.delete_source_button.click()
    ask_delete.assert_not_called()
    assert w.grid_view.images() == []
    assert w.store.get_image(image.id).file_path == str(saved_path)
    assert w.store.image_ids_for_collection(target) == {image.id}
    assert saved_path.read_bytes() == original.read_bytes()

    w.store.add_temporary_favorites([image.id])
    w._refresh_collections(select_collection_id=target)
    w._reload_images(reveal_image_id=image.id)
    menu = w._build_grid_context_menu(selected_images=[image], context_image=image)
    action = next(action for action in menu.actions() if action.data() == "remove_from_temporary_favorites")
    with patch.object(w, "_build_grid_context_menu", return_value=SimpleNamespace(exec=lambda _: action)):
        w._show_grid_context_menu(image, QPoint())
    assert w.store.temporary_favorite_ids([image.id]) == set()
    assert w.store.image_ids_for_collection(target) == {image.id}

    w.store.add_temporary_favorites([image.id])
    w._show_temporary_favorites(reveal_image_id=image.id)
    with (
        patch("eidory.ui.collection_picker.CollectionPickerDialog.exec", new=select_nested_folder),
        patch.object(w, "_confirm_batch_operation", return_value=True),
    ):
        w._move_selection_to_collection_dialog()
    w.store.initialize()
    assert w.store.temporary_favorite_ids([image.id]) == set()
    assert w.store.image_ids_for_collection(target) == {image.id}
    assert saved_path.read_bytes() == original.read_bytes()


def test_saved_filename_search_stays_editable_as_filename(window):
    advanced = (FilterGroup((SearchFilter("keyword", "plane"), SearchFilter("keyword", "car")), "any"),)
    saved = FilterPlan(include=advanced, quick_include=SearchFilter("filename", "red"),
                       quick_exclude=SearchFilter("filename", "plane"))
    grouped = saved.with_grouped_quick_filters()
    window.filter_workflow.apply(FilterPlan.from_payload(saved.to_payload()))
    window._poll_events()
    panel = window.filter_panel
    assert window.filter_workflow.plan() == grouped
    assert {im.file_name for im in window.grid_view.images()} == {"red-car.png"}
    assert not panel.quick_fields["exclude"].text()
    assert not panel.quick_strength_sliders["exclude"].isVisible()
    panel.edit_condition("exclude", 0, 0)
    editor = panel.condition_editors["exclude"][0]
    assert editor.kind_combo.currentData() == "filename"
    assert editor.text_input.text() == "plane"
    editor.text_input.setText("car")
    editor.text_input.returnPressed.emit()
    window._poll_events()
    assert [im.file_name for im in window.grid_view.images()] == ["red-plane.png"]
    assert window.filter_workflow.plan().include == grouped.include
    window.filter_workflow.undo()
    window._poll_events()
    assert window.filter_workflow.plan() == grouped


def test_quick_semantic_entries_join_groups_and_can_be_retuned_live(window):
    panel = window.filter_panel
    include = panel.quick_fields["include"]
    exclude = panel.quick_fields["exclude"]
    assert not panel.quick_strength_sliders["include"].isVisible()
    assert not panel.quick_strength_sliders["exclude"].isVisible()
    include.setText("plane")
    assert panel.quick_strength_sliders["include"].isVisible()
    panel.quick_strength_sliders["include"].setValue(95)
    QTest.qWait(500)
    assert not window.filter_workflow.plan().has_conditions
    assert panel.has_pending_edits
    include.returnPressed.emit()
    window._poll_events()
    assert not include.text() and not panel.quick_strength_sliders["include"].isVisible()
    assert window.filter_workflow.plan().include == (FilterGroup((SearchFilter("semantic", "plane", 95),)),)
    assert "1 项 · plane" in panel.section_toggles["include"].accessibleName()
    assert len(window.grid_view.images()) == 1
    assert panel.condition_count_labels["include", 0, 0].text() == "匹配 1 张"

    def drag(side, strength):
        slider = panel.strength_sliders[side, 0, 0]
        with patch.object(window.search_service, "semantic_search", side_effect=AssertionError("reuse existing scores")):
            slider.setSliderDown(True)
            slider.setValue(strength)
            slider.setSliderDown(False)

    drag("include", 0)
    assert len(window.grid_view.images()) == 4
    assert panel.condition_count_labels["include", 0, 0].text() == "匹配 4 张"
    exclude.setText("boat")
    panel.quick_strength_sliders["exclude"].setValue(100)
    exclude.returnPressed.emit()
    window._poll_events()
    assert len(window.grid_view.images()) == 3
    assert window.filter_workflow.plan().exclude == (FilterGroup((SearchFilter("semantic", "boat", 100),)),)
    assert panel.condition_count_labels["exclude", 0, 0].text() == "匹配 1 张"
    drag("exclude", 0)
    assert not window.grid_view.images()
    window.filter_workflow.undo()
    window._poll_events()
    assert panel.strength_sliders["exclude", 0, 0].value() == 100
    assert panel.strength_sliders["include", 0, 0].value() == 0


RED = SearchFilter("color", (255, 0, 0), 50)
PLANE = SearchFilter("keyword", "plane")


@pytest.mark.parametrize("mode,expected", [
    ("all", {"red-car.png", "blue-plane.png", "blue-boat.png"}),
    ("any", {"blue-boat.png"}),
])
def test_exclusion_group_boolean_modes(library, mode, expected):
    _, store, images = library
    engine = FilterEngine(store, FakeSearch(images))
    result = engine.evaluate(FilterPlan(exclude=(FilterGroup((RED, PLANE), mode),)), images)
    assert visible_names(result) == expected


def test_separate_batches_union_and_empty_groups_do_not_exclude(library):
    _, store, images = library
    engine = FilterEngine(store, FakeSearch(images))
    result = engine.evaluate(FilterPlan(exclude=(FilterGroup((RED,)), FilterGroup((PLANE,)), FilterGroup((), "all"))), images)
    assert visible_names(result) == {"blue-boat.png"}
    assert visible_names(engine.evaluate(FilterPlan(exclude=(FilterGroup(),)), images)) == {im.file_name for im in images}


def test_scored_rules_are_order_independent_and_use_full_scope(library):
    _, store, images = library
    search = FakeSearch(images)
    engine = FilterEngine(store, search)
    semantic = SearchFilter("semantic", "planes", 50)
    first = engine.evaluate(FilterPlan((FilterGroup((semantic, RED)),)), images)
    second = engine.evaluate(FilterPlan((FilterGroup((RED, semantic)),)), images)
    assert visible_names(first) == visible_names(second) == {"red-plane.png", "red-car.png"}
    assert all(scope == {im.id for im in images} for scope in search.scopes)


def test_required_semantics_verify_the_group_and_rank_by_the_whole_scene(window):
    w = window
    base = w.search_service.images
    boat_only, japan_only, fourth, best = base
    values = {
        "船": [.95, .00, .73, .60],
        "日本": [.00, .95, .64, .73],
        "同一画面中同时出现船和日本": [.99, .99, .65, .92],
    }

    def semantic(query, **kwargs):
        hits = [replace(im, score=score) for im, score in zip(base, values[query])]
        return SimpleNamespace(images=hits, searchable_count=len(hits), candidate_limit=len(hits))

    boat, japan = (SearchFilter("semantic", term, 50) for term in ("船", "日本"))
    with patch.object(w.search_service, "semantic_search", side_effect=semantic) as search:
        apply(w, FilterPlan(include=(FilterGroup((boat, japan)),)))
        assert [im.id for im in w.grid_view.images()] == [best.id, fourth.id]
        assert not w.workflow_upgrade.match_badges
        assert w.sort_combo.currentText() == "相关度优先"
        assert w.workflow_upgrade.result_mode.isHidden()
        assert w.workflow_upgrade.result_mode.findData("船") < 0
        assert search.call_count == 3

        search.reset_mock()
        apply(w, FilterPlan(include=(FilterGroup((boat, japan), "any"),)))
        assert {im.id for im in w.grid_view.images()} == {im.id for im in base}
        assert w.workflow_upgrade.match_badges[boat_only.id] == ["命中：船"]
        assert w.workflow_upgrade.match_badges[japan_only.id] == ["命中：日本"]
        assert search.call_count == 2


def test_joint_scores_only_rank_the_independent_intersection_and_strength_replays_it(library):
    _, store, photos = library
    base = [replace(photos[0], id=i) for i in range(1, 41)]
    boat, japan = (SearchFilter("semantic", term, 50) for term in ("船", "日本"))
    plan = FilterPlan(include=(FilterGroup((boat, japan)),))

    def semantic(query, **kwargs):
        scores = {"船": [.99, .65], "日本": [.59, .70], "同一画面中同时出现船和日本": [.05, .92]}
        hits = [replace(im, score=score) for im, score in zip(base, [*scores[query], *([.15] * 38)])]
        return SimpleNamespace(images=hits, searchable_count=len(hits), candidate_limit=len(hits))

    engine = FilterEngine(store, SimpleNamespace(semantic_search=semantic))
    result = engine.evaluate(plan, base)
    # The first image passes both terms but ranks last for the combined text.
    assert [im.id for im in result.images] == [2, 1]
    assert result.condition_match_counts == {boat: 2, japan: 2}
    stricter = replace(plan, include=(FilterGroup((replace(boat, score_threshold=90), japan)),))
    replay = rethreshold_result(result, stricter)
    assert [im.id for im in replay.images] == [1]
    assert replay.condition_match_counts == {stricter.include[0].filters[0]: 1, japan: 2}
    assert [im.id for im in engine.evaluate(stricter, base).images] == [1]


def test_semantic_group_modes_combine_the_same_independent_hits_on_both_sides(library):
    _, store, photos = library
    base = [replace(photos[0], id=i) for i in range(1, 81)]
    boat, japan = (SearchFilter("semantic", term, 50) for term in ("船", "日本"))
    scores = {"船": [.32, .31, .09, .27], "日本": [.29, .09, .30, .18],
              "同一画面中同时出现船和日本": [.31, .31, .30, .32]}

    def semantic(query, **kwargs):
        hits = [replace(im, score=score) for im, score in zip(base, scores[query] + [.12] * 76)]
        return SimpleNamespace(images=hits, searchable_count=len(hits), candidate_limit=len(hits))

    engine = FilterEngine(store, SimpleNamespace(semantic_search=semantic))
    def kept(group):
        return {im.id for im in engine.evaluate(FilterPlan(include=(group,)), base).images}
    boat_ids, japan_ids = (kept(FilterGroup((term,))) for term in (boat, japan))
    assert boat_ids == {1, 2, 4}
    assert japan_ids == {1, 3}
    for mode, expected in (("all", boat_ids & japan_ids), ("any", boat_ids | japan_ids)):
        group = FilterGroup((boat, japan), mode)
        assert kept(group) == expected
        exclude = engine.evaluate(FilterPlan(exclude=(group,)), base)
        assert exclude.excluded_image_ids == expected
        assert not exclude.joint_semantic_scores
        assert kept(FilterGroup((boat,), mode)) == boat_ids
        assert engine.evaluate(FilterPlan(exclude=(FilterGroup((boat,), mode),)), base).excluded_image_ids == boat_ids


def test_exclusion_strength_is_independent_of_positive_strength(library):
    _, store, images = library
    engine = FilterEngine(store, FakeSearch(images))
    plan = FilterPlan((FilterGroup((SearchFilter("semantic", "planes", 10),)),), (FilterGroup((RED,)),))
    first = engine.evaluate(plan, images)
    second = engine.evaluate(replace(plan, include=(FilterGroup((SearchFilter("semantic", "planes", 50),)),)), images)
    assert first.excluded_image_ids == second.excluded_image_ids


def test_filter_plan_roundtrip_preserves_groups_and_rejects_corruption():
    plan = FilterPlan((FilterGroup((PLANE,)),), (FilterGroup((RED, PLANE), "any"), FilterGroup((SearchFilter("size", "small"),))))
    assert FilterPlan.from_payload(json.loads(json.dumps(plan.to_payload()))) == plan
    broken = plan.to_payload()
    broken["exclude"][0]["match_mode"] = "oops"
    with pytest.raises(ValueError):
        FilterPlan.from_payload(broken)


def test_legacy_quick_filters_become_groups_without_changing_membership(library):
    _, store, images = library
    engine = FilterEngine(store, FakeSearch(images))
    red = SearchFilter("filename", "red")
    blue = SearchFilter("filename", "blue")
    boat = SearchFilter("filename", "boat")
    plane = SearchFilter("filename", "plane")
    for mode in ("all", "any"):
        groups = (FilterGroup((red, blue), mode), FilterGroup((boat,), "any"))
        for section, quick in (("include", plane), ("exclude", blue)):
            old = FilterPlan(**{section: groups, "quick_" + section: quick})
            normalized = FilterPlan.from_payload(old.to_payload())
            assert normalized.quick_include is normalized.quick_exclude is None
            assert FilterPlan.from_payload(normalized.to_payload()) == normalized
            assert visible_names(engine.evaluate(old, images)) == visible_names(engine.evaluate(normalized, images))


def test_old_node_extracts_reference_phrases_before_grouping_its_quick_conditions():
    scene = SearchFilter("semantic", "海边", 30)
    detail = SearchFilter("semantic", "甲板", 65)
    gate = SearchFilter("semantic", "冬天", 42)
    omitted = SearchFilter("filename", "plane")
    old = FilterPlan(include=(FilterGroup((scene, detail), "any"),), exclude=(FilterGroup((RED,)),),
                     quick_include=gate, quick_exclude=omitted)
    plan = FilterPlan.from_payload(old.to_payload(), reference_names=[scene.value, detail.value])
    assert plan.reference == (scene, detail)
    assert plan.include == (FilterGroup((gate,)),)
    assert plan.exclude == (FilterGroup((omitted, RED), "any"),)
    assert plan == FilterPlan.from_payload(plan.to_payload(), reference_names=[scene.value, detail.value])


def apply(window, plan):
    window.filter_panel.draft = plan
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    QApplication.processEvents()


def test_edits_wait_for_manual_search(window):
    panel = window.filter_panel
    panel.put_condition("include", 0, PLANE)
    assert len(window.grid_view.images()) == 4
    assert "条件未应用" in panel.status_label.text()
    QTest.qWait(550)
    window._poll_events()
    assert len(window.grid_view.images()) == 4
    QTest.mouseClick(panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert {im.file_name for im in window.grid_view.images()} == {"red-plane.png", "blue-plane.png"}


def test_remove_earlier_condition_restores_original_scope(window):
    apply(window, FilterPlan((FilterGroup((SearchFilter("keyword", "red"),)),)))
    window.filter_panel.put_condition("include", 0, PLANE)
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert [im.file_name for im in window.grid_view.images()] == ["red-plane.png"]
    window.filter_panel.remove_condition("include", 0, 0)
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert {im.file_name for im in window.grid_view.images()} == {"red-plane.png", "blue-plane.png"}
    assert window.current_chain_base_image_ids is None


def test_switch_exclusion_mode_then_undo(window):
    plan = FilterPlan(exclude=(FilterGroup((RED, PLANE), "all"),))
    apply(window, plan)
    assert len(window.grid_view.images()) == 3
    window.filter_panel.set_group_mode("exclude", 0, "any")
    window._poll_events()
    assert [im.file_name for im in window.grid_view.images()] == ["blue-boat.png"]
    QTest.mouseClick(window.filter_panel.undo_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert len(window.grid_view.images()) == 3
    assert window.filter_panel.applied.exclude[0].match_mode == "all"


def test_preset_restore_replaces_exclusions_and_restores_strength(window):
    plan = FilterPlan(exclude=(FilterGroup((RED, PLANE), "all"),))
    apply(window, plan)
    payload = json.loads(json.dumps(window._current_view_payload()))
    apply(window, FilterPlan(exclude=(FilterGroup((PLANE,)),)))
    window._apply_view_payload(payload)
    window._poll_events()
    assert window.filter_workflow.plan() == plan
    assert len(window.grid_view.images()) == 3
    old_preset = {"version": 1, "search_filters": [{"kind": "keyword", "value": "plane"}]}
    window._apply_view_payload(old_preset)
    window._poll_events()
    assert not window.result_exclusion_filters
    assert {im.file_name for im in window.grid_view.images()} == {"red-plane.png", "blue-plane.png"}


def test_frozen_scope_stays_explicit_and_empty_filters_restore_it(window):
    apply(window, FilterPlan((FilterGroup((PLANE,)),)))
    window.filter_workflow.freeze_scope()
    window._poll_events()
    assert len(window.grid_view.images()) == 2
    assert "固定" in window.filter_panel.scope_button.text()
    apply(window, FilterPlan(exclude=(FilterGroup((RED,)),)))
    assert [im.file_name for im in window.grid_view.images()] == ["blue-plane.png"]
    window.filter_panel.clear_draft()
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert len(window.grid_view.images()) == 2


def test_condition_editor_does_not_run_search_and_keeps_threshold(window):
    with patch.object(window.search_service, "color_search", side_effect=AssertionError("unexpected search")):
        editor = FilterConditionEditor(condition=RED, label_for=window._filter_label, pick_values=window.filter_workflow.pick_values, parent=window)
        editor.strength_slider.setValue(73)
        assert editor.condition() == replace(RED, score_threshold=73)


def test_metadata_exclusion_uses_same_group_engine(window):
    plan = FilterPlan(exclude=(FilterGroup((SearchFilter("orientation", "landscape"), PLANE), "all"),))
    apply(window, plan)
    assert {im.file_name for im in window.grid_view.images()} == {"red-car.png", "blue-boat.png"}


def test_unknown_ai_tags_do_not_match_exclusion(window):
    plan = FilterPlan(exclude=(FilterGroup((SearchFilter("ai_vision", "weather:rain"),)),))
    apply(window, plan)
    assert len(window.grid_view.images()) == 4


def test_manual_exclusions_clear_only_on_apply_and_undo_restores(window):
    apply(window, FilterPlan((FilterGroup((PLANE,)),)))
    hidden = window.grid_view.images()[0].id
    window.result_excluded_image_ids.add(hidden)
    window._refresh_visible_results_after_result_management_change()
    assert len(window.grid_view.images()) == 1
    window.filter_panel.clear_draft()
    assert len(window.grid_view.images()) == 1
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert len(window.grid_view.images()) == 4
    window.filter_workflow.undo()
    window._poll_events()
    assert len(window.grid_view.images()) == 1
    assert hidden in window.result_excluded_image_ids


@pytest.mark.parametrize("mode", ["all", "any"])
def test_context_folder_exclusion_only_subtracts_from_the_current_search_wall(window, mode):
    w = window
    outside, last, selected, first = sorted(w.search_service.images, key=lambda im: im.file_name)
    parent = w.store.create_collection("黑白摄影")
    child = w.store.create_collection("人像", parent)
    other = w.store.create_collection("其他命中")
    w.store.assign_images_to_collection([selected.id], child)
    if mode == "all":
        w.store.assign_images_to_collection([outside.id], parent)
    w.store.assign_images_to_collection([first.id, last.id], other)
    w._set_combo_to_data(w.sort_combo, "name")
    w._set_combo_to_data(w.sort_order_combo, "asc")
    query = SearchFilter("semantic", "古代", 50)
    scene = SearchFilter("semantic", "三个人在船上", 0)
    plan = FilterPlan(include=(FilterGroup((query, scene), mode),))

    def semantic(term, **kwargs):
        hits = [replace(im, score=score) for im, score in
                ((first, .98), (selected, .9), (last, .8), (outside, .01 if term == query.value else .75))]
        return SimpleNamespace(images=hits, searchable_count=4, candidate_limit=4)

    def wall_ids():
        return [im.id for im in w.grid_view.images()]

    with patch.object(w.search_service, "semantic_search", side_effect=semantic) as search:
        apply(w, plan)
        views = w.workflow_upgrade.result_mode
        if mode == "any":
            w._set_combo_to_data(views, query.value)
        assert wall_ids() == [first.id, selected.id, last.id]
        target = views.currentData()
        w.grid_view.select_image_id(selected.id)
        menu = w._build_grid_context_menu(selected_images=[selected], context_image=selected)
        action = next(a for a in menu.findChildren(QAction) if a.data() == f"exclude_collection:{parent}")
        query_count = search.call_count
        with patch.object(w, "_build_grid_context_menu", return_value=SimpleNamespace(exec=lambda _: action)):
            w._show_grid_context_menu(selected, QPoint())
        assert wall_ids() == [first.id, last.id]
        assert w.current_result_mode == "search_chain"
        assert w.filter_workflow.plan() == plan
        assert w.sort_combo.currentData() == "relevance"
        assert views.currentData() == target
        assert w.result_excluded_collection_ids == {parent}
        assert not w.store.list_search_excluded_collection_ids()
        assert "显示 2 张" in w.filter_panel.result_label.text()
        assert "影响 1 张" in w.statusBar().currentMessage()
        if mode == "any":
            assert views.currentText().endswith("2 张")
            assert first.id in w.grid_view._badges_by_image_id

        w._exclude_collection_from_results(other)
        assert wall_ids() == []
        assert "显示 0 张" in w.filter_panel.result_label.text()
        w._remove_result_collection_exclusion(other)
        assert wall_ids() == [first.id, last.id]
        w._remove_result_collection_exclusion(parent)
        assert wall_ids() == [first.id, selected.id, last.id]
        assert search.call_count == query_count

        w.grid_view.select_image_id(selected.id)
        w._exclude_collection_from_results(parent)
        w.filter_panel.undo_button.click()
        w._poll_events()
        assert wall_ids() == [first.id, selected.id, last.id]
        assert views.currentData() == target
        assert w.grid_view.selected_image_ids() == [selected.id]
        assert not w.result_excluded_collection_ids


def test_hiding_folder_preserves_visual_preference_order(window):
    w = window
    apply(w, FilterPlan(include=(FilterGroup((SearchFilter("semantic", "船", 0),)),)))
    first, preferred, *tail = w.grid_view.images()
    collection = w.store.create_collection("末两张")
    w.store.assign_images_to_collection([im.id for im in tail], collection)
    w.simple_search.context = w.simple_search.signature()
    w.simple_search.scores = {preferred.id: .8}
    w.workflow_upgrade.display_results()
    original = [im.id for im in w.grid_view.images()]
    assert original[:2] == [preferred.id, first.id]
    w._exclude_collection_from_results(collection)
    assert [im.id for im in w.grid_view.images()] == original[:2]
    w._remove_result_collection_exclusion(collection)
    assert [im.id for im in w.grid_view.images()] == original


def test_empty_results_can_recover_by_removing_exclusion(window):
    apply(window, FilterPlan(exclude=(FilterGroup((SearchFilter("file_type", "media:image"),)),)))
    assert not window.grid_view.images()
    window.filter_panel.remove_group("exclude", 0)
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert len(window.grid_view.images()) == 4


def test_switch_from_project_to_whole_library_releases_fixed_scope(window):
    images = window.grid_view.images()
    project_id = window.store.create_temporary_project("测试范围", [images[0].id])
    window._load_temporary_project(project_id)
    assert window.filter_workflow.base_context()[0] == {images[0].id}
    window.filter_workflow.select_all_scope()
    window._poll_events()
    assert len(window.grid_view.images()) == 4
    assert window.filter_workflow.scope == {"kind": "sidebar"}


def test_disk_scope_restore_and_sidebar_selection_release_snapshot(window):
    window.folder_tree.setCurrentItem(window.folder_tree.topLevelItem(1))
    prefix = window._selected_folder_path_prefix()
    assert prefix
    apply(window, FilterPlan((FilterGroup((PLANE,)),)))
    payload = window._current_view_payload()
    window.filter_workflow.freeze_scope()
    window._poll_events()
    window.folder_tree.setCurrentItem(window.folder_tree.topLevelItem(0))
    window._poll_events()
    assert len(window.grid_view.images()) == 4
    assert window.filter_workflow.scope == {"kind": "sidebar"}
    window._apply_view_payload(payload)
    window._poll_events()
    assert window._selected_folder_path_prefix() == prefix
    assert len(window.grid_view.images()) == 2


def test_stale_query_cannot_replace_wall_or_unlock_new_query(window):
    pending = []
    with patch.object(window, "_start_background_task", side_effect=lambda target, **kw: pending.append(target)):
        window.filter_workflow.apply(FilterPlan((FilterGroup((PLANE,)),)))
        assert len(pending) == 1
        window.folder_tree.setCurrentItem(window.folder_tree.topLevelItem(1))
        assert len(pending) == 2
        pending[0]()
        window._poll_events()
        assert not window.filter_panel.apply_button.isEnabled()
        assert len(window.grid_view.images()) == 4
        pending[1]()
        window._poll_events()
        assert window.filter_panel.apply_button.isEnabled()
        assert len(window.grid_view.images()) == 2


def test_failed_query_keeps_completed_wall_and_can_retry(window):
    apply(window, FilterPlan((FilterGroup((PLANE,)),)))
    before = [im.id for im in window.grid_view.images()]
    plan = FilterPlan(exclude=(FilterGroup((RED,)),))
    with patch.object(window.search_service, "color_search", side_effect=RuntimeError("sample failure")):
        apply(window, plan)
    assert [im.id for im in window.grid_view.images()] == before
    assert "筛选失败" in window.filter_panel.status_label.text()
    assert window.filter_panel.apply_button.isEnabled()
    apply(window, plan)
    assert {im.file_name for im in window.grid_view.images()} == {"blue-plane.png", "blue-boat.png"}


def test_multiple_positive_and_negative_groups_survive_preset(window):
    plan = FilterPlan(
        (FilterGroup((PLANE,)), FilterGroup((SearchFilter("keyword", "boat"),))),
        (FilterGroup((RED, PLANE), "all"), FilterGroup((SearchFilter("keyword", "boat"),))),
    )
    apply(window, plan)
    payload = json.loads(json.dumps(window._current_view_payload()))
    window.filter_workflow.select_all_scope()
    window._apply_view_payload(payload)
    window._poll_events()
    assert window.filter_workflow.plan() == plan
    assert [im.file_name for im in window.grid_view.images()] == ["blue-plane.png"]


def test_real_color_features_use_same_boolean_exclusion(library):
    from eidory.core.search_service import SearchService
    paths, store, images = library
    service = SearchService(store=store, embedding_provider=None, vector_index=None)
    result = FilterEngine(store, service).evaluate(FilterPlan(exclude=(FilterGroup((RED, PLANE)),)), images)
    assert visible_names(result) == {"red-car.png", "blue-plane.png", "blue-boat.png"}
    assert result.color_indexed_count == 4


def test_deleted_preset_collection_stays_empty(window):
    cid = window.store.create_collection("plane references")
    ids = [im.id for im in window.grid_view.images() if "plane" in im.file_name]
    window.store.assign_images_to_collection(ids, cid)
    window._refresh_collections(select_collection_id=cid)
    apply(window, FilterPlan(exclude=(FilterGroup((RED,)),)))
    payload = window._current_view_payload()
    assert payload["filter_scope"] == {"kind": "collections", "collection_ids": [cid]}
    window.store.delete_collection(cid)
    window._apply_view_payload(payload)
    window._poll_events()
    assert not window.grid_view.images()
    assert window.filter_workflow.base_context()[0] == set()


def test_multiple_folder_scope_and_tag_exclusion(window):
    images = window.grid_view.images()
    red = window.store.create_collection("red")
    blue = window.store.create_collection("blue")
    window.store.assign_images_to_collection([im.id for im in images if "red" in im.file_name], red)
    window.store.assign_images_to_collection([im.id for im in images if "blue" in im.file_name], blue)
    for im in images:
        if "plane" in im.file_name:
            window.store.set_image_tags(im.id, ["飞机"])
    tag_id = next(t.id for t in window.store.list_tags() if t.tag_name == "飞机")
    window.filter_workflow.scope = {"kind": "collections", "collection_ids": [red, blue]}
    plan = FilterPlan(exclude=(FilterGroup((RED, SearchFilter("tag", f"all:{tag_id}")), "all"),))
    apply(window, plan)
    assert {im.file_name for im in window.grid_view.images()} == {"red-car.png", "blue-plane.png", "blue-boat.png"}


def test_pending_query_keeps_completed_exclusions_and_disables_sort_and_save(window):
    apply(window, FilterPlan(exclude=(FilterGroup((RED, PLANE), "all"),)))
    before = {im.id for im in window.grid_view.images()}
    pending = []
    with patch.object(window, "_start_background_task", side_effect=lambda target, **kw: pending.append(target)):
        window.filter_workflow.apply(FilterPlan(exclude=(FilterGroup((RED, PLANE), "any"),)))
        assert not window.sort_combo.isEnabled()
        window._build_save_search_menu()
        assert not window.save_search_menu.actions()[1].isEnabled()
        window._on_sort_changed()
        assert {im.id for im in window.grid_view.images()} == before
        pending[0]()
        window._poll_events()
    assert len(window.grid_view.images()) == 1
    assert window.sort_combo.isEnabled()


def test_live_strength_broadens_from_full_scope_without_search_and_undoes_one_drag(window):
    semantic = SearchFilter("semantic", "plane", 95)
    plan = FilterPlan((FilterGroup((semantic,)),))
    apply(window, plan)
    assert len(window.grid_view.images()) == 1
    panel = window.filter_panel
    slider = panel.strength_sliders["include", 0, 0]
    history_length = len(window.filter_workflow.history)
    with patch.object(window.search_service, "semantic_search", side_effect=AssertionError("live adjustment must reuse scores")):
        slider.setSliderDown(True)
        slider.setValue(50)
        for _ in range(20):
            if len(window.grid_view.images()) == 3:
                break
            QTest.qWait(50)
        assert len(window.grid_view.images()) == 3
        assert slider.isSliderDown()
        assert panel.strength_sliders["include", 0, 0] is slider
        slider.setValue(0)
        for _ in range(20):
            if len(window.grid_view.images()) == 4:
                break
            QTest.qWait(50)
        assert len(window.grid_view.images()) == 4
        assert len(window.filter_workflow.history) == history_length + 1
        slider.setValue(85)
        slider.setSliderDown(False)
        assert len(window.grid_view.images()) == 1  # release flushes the last value
        payload = window._current_view_payload()
        assert FilterPlan.from_payload(payload["filter_plan"]).positive_filters[0].score_threshold == 85
    window.filter_workflow.undo()
    window._poll_events()
    assert window.filter_workflow.plan() == plan
    assert len(window.grid_view.images()) == 1


@pytest.mark.parametrize("side", ["include", "exclude"])
def test_drag_keeps_slider_track_and_match_count_stable_between_updates(window, side):
    japan = SearchFilter("semantic", "日本", 50)
    boat = SearchFilter("semantic", "船", 0)
    plan = FilterPlan(**{side: (FilterGroup((japan, boat)),)})
    apply(window, plan)
    panel = window.filter_panel
    panel.toggle_conditions(side)
    window.current_chain_result = replace(
        window.current_chain_result, scope_count=27_156, condition_match_counts={japan: 2951, boat: 27_061}
    )
    window.filter_workflow.sync()
    QApplication.processEvents()
    slider = panel.strength_sliders[side, 0, 0]
    count = panel.condition_count_labels[side, 0, 0]

    def track():
        return slider.mapToGlobal(QPoint()), slider.size()

    before = track()
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    handle = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                           QStyle.SubControl.SC_SliderHandle, slider)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=handle.center())
    end = QPoint(slider.width() - 1, handle.center().y())
    QTest.mouseMove(slider, end)
    assert slider.isSliderDown() and slider.value() == 100
    window.filter_workflow._strength_timer.stop()
    QApplication.processEvents()
    assert track() == before
    assert count.isVisible() and count.text() == "匹配 2,951 张"
    assert not panel.apply_button.isVisible()

    window.filter_workflow.flush_strength()
    QApplication.processEvents()
    assert count.text() == "匹配 1 张"
    assert track() == before
    assert panel.strength_sliders[side, 0, 0] is slider
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=end)
    assert not slider.isSliderDown() and slider.value() == 100


@pytest.mark.parametrize("mode, expected", [("all", (3, 2, 3)), ("any", (1, 0, 1))])
def test_live_exclusion_strength_preserves_group_logic(window, mode, expected):
    apply(window, FilterPlan(exclude=(FilterGroup((RED, PLANE), mode),)))
    assert len(window.grid_view.images()) == expected[0]
    slider = window.filter_panel.strength_sliders["exclude", 0, 0]
    with patch.object(window.search_service, "color_search", side_effect=AssertionError("no new color search")):
        slider.setSliderDown(True)
        slider.setValue(0)
        QTest.qWait(80)
        assert len(window.grid_view.images()) == expected[1]
        slider.setValue(100)
        slider.setSliderDown(False)
        assert len(window.grid_view.images()) == expected[2]
        assert "排除更少" in slider.toolTip()


def test_live_strength_keeps_other_cutoffs_and_new_draft_staged(window):
    semantic = SearchFilter("semantic", "plane", 95)
    plan = FilterPlan((FilterGroup((semantic, RED)),))
    apply(window, plan)
    slider = window.filter_panel.strength_sliders["include", 0, 0]
    slider.setValue(0)
    window.filter_workflow.finish_strength()
    assert len(window.grid_view.images()) == 2  # red condition still applies
    assert window.filter_workflow.plan().positive_filters[1] == RED
    window.filter_panel.put_condition("include", 0, PLANE)
    slider = window.filter_panel.strength_sliders["include", 0, 0]
    slider.setValue(100)
    QTest.qWait(80)
    assert len(window.grid_view.images()) == 2
    assert "条件未应用 · 上次结果" in window.filter_panel.status_label.text()
    QTest.mouseClick(window.filter_panel.apply_button, Qt.MouseButton.LeftButton)
    window._poll_events()
    assert len(window.grid_view.images()) == 1
    assert window.filter_workflow.plan().positive_filters[0].score_threshold == 100


def test_pending_live_adjustment_cannot_replay_after_scope_query_starts(window):
    plan = FilterPlan((FilterGroup((SearchFilter("semantic", "plane", 95),)),))
    apply(window, plan)
    slider = window.filter_panel.strength_sliders["include", 0, 0]
    slider.setValue(0)
    # A background refresh supersedes the cached query before the 40 ms tick.
    jobs = []
    with patch.object(window, "_start_background_task", side_effect=lambda target, **kw: jobs.append(target)):
        window._execute_search_chain(operation_mode="recompute")
        QTest.qWait(80)
        assert len(window.grid_view.images()) == 1
        assert not slider.isEnabled()
        jobs[0]()
        window._poll_events()
    assert window.current_chain_result.evaluated_plan == plan
    assert len(window.grid_view.images()) == 1


def test_inline_filter_disclosure_collapses_on_outside_click(window):
    window.resize(1400, 900)
    panel = window.filter_panel
    QTest.qWait(50)
    gallery_size = window.center_result_stack.size()
    card_heights = {key: card.height() for key, card in panel.section_boxes.items()}

    conditions = tuple(SearchFilter("semantic", f"场景 {index}", 50) for index in range(20))
    panel.set_plan(FilterPlan((FilterGroup(conditions[:10]), FilterGroup(conditions[10:])),
                             (FilterGroup((RED,)),)), force=True)
    QTest.qWait(50)
    assert window.center_result_stack.size() == gallery_size
    for key, card in panel.section_boxes.items():
        assert card.height() == card_heights[key]
        field = panel.quick_fields[key]
        slider = panel.quick_strength_sliders[key]
        assert field.isVisible() and not slider.isVisible()
        assert card.isAncestorOf(field) and card.isAncestorOf(slider)
        assert not panel.section_details[key].isVisible()

    panel.section_toggles["include"].click()
    QTest.qWait(50)
    include = panel.section_details["include"]
    assert include.isVisible()
    assert include.isAncestorOf(panel.condition_rows["include", 1, 9])
    assert panel.section_scrolls["include"].verticalScrollBar().maximum() > 0
    assert not include.isWindow()
    assert window.center_result_stack.height() < gallery_size.height()

    panel.section_toggles["exclude"].click()
    QTest.qWait(50)
    exclude = panel.section_details["exclude"]
    assert not include.isVisible() and exclude.isVisible()
    assert exclude.isAncestorOf(panel.condition_rows["exclude", 0, 0])
    QTest.mouseClick(panel.quick_fields["include"], Qt.MouseButton.LeftButton)
    QTest.qWait(50)
    assert not exclude.isVisible()
    assert window.center_result_stack.size() == gallery_size

    apply(window, FilterPlan(exclude=(FilterGroup((RED,)), FilterGroup((PLANE,)))))
    QTest.qWait(50)
    assert window.current_result_mode == "search_chain"
    assert window.center_result_stack.size() == gallery_size


@pytest.mark.parametrize("section", ["include", "exclude"])
def test_card_add_button_and_quick_entry_follow_the_selected_group(window, section):
    panel = window.filter_panel
    title = "保留" if section == "include" else "排除"
    panel.set_plan(FilterPlan(**{section: (FilterGroup((RED,)),)}), force=True)
    card_add = panel.section_buttons[section]
    card_add.click()
    editor, index, _ = panel.condition_editors[section]
    assert index == 0
    editor.cancelled.emit()

    assert not panel.group_mode_buttons
    panel.add_group(section)
    QApplication.processEvents()
    assert panel.active_groups[section] == 1
    assert card_add.text() == "添加到第 2 组…"
    card_add.click()
    assert panel.condition_editors[section][1] == 1
    panel.condition_editors[section][0].cancelled.emit()
    field = panel.quick_fields[section]
    field.setText("日本")
    field.returnPressed.emit()
    window._poll_events()
    groups = getattr(panel.applied, section)
    assert groups[0].filters == (RED,) and groups[1].filters == (SearchFilter("semantic", "日本", 50),)
    assert " 或 日本" in panel.section_toggles[section].accessibleName()
    panel.section_toggles[section].click()
    panel.group_selectors[section, 0].click()
    field.setText("船")
    field.returnPressed.emit()
    window._poll_events()
    assert getattr(panel.applied, section)[0].filters == (RED, SearchFilter("semantic", "船", 50))
    assert " 且 船" in panel.section_toggles[section].accessibleName()
    assert (section, 0, "all") in panel.group_mode_buttons
    assert (section, 1, "all") not in panel.group_mode_buttons


@pytest.mark.parametrize("section", ["include", "exclude"])
def test_inline_group_choice_updates_results_and_retains_disclosure(window, section):
    panel = window.filter_panel
    apply(window, FilterPlan(**{section: (FilterGroup((RED, PLANE)),)}))
    previous_ids = [im.id for im in window.grid_view.images()]
    QTest.mouseClick(panel.section_toggles[section], Qt.MouseButton.LeftButton)
    all_button, any_button = (panel.group_mode_buttons[section, 0, mode] for mode in ("all", "any"))
    assert all_button.isChecked()
    QTest.mouseClick(any_button, Qt.MouseButton.LeftButton)
    QTest.qWait(25)
    assert panel.section_details[section].isVisible()
    assert any_button.isVisible() and any_button.isChecked() and not all_button.isChecked()
    assert getattr(panel.draft, section)[0].match_mode == "any"
    window._poll_events()
    assert panel.section_details[section].isVisible()
    assert getattr(panel.applied, section)[0].match_mode == "any"
    assert [im.id for im in window.grid_view.images()] != previous_ids


def test_match_mode_value_change_applies_without_a_mouse_click(window):
    panel = window.filter_panel
    apply(window, FilterPlan(include=(FilterGroup((RED, PLANE)),)))
    panel.section_toggles["include"].click()
    panel.group_mode_buttons["include", 0, "any"].setChecked(True)
    window._poll_events()
    assert panel.applied.include[0].match_mode == "any"
    assert len(window.grid_view.images()) == 3


@pytest.mark.parametrize("section", ["include", "exclude"])
def test_live_mode_switch_is_not_blocked_by_an_empty_new_condition(window, section):
    panel = window.filter_panel
    apply(window, FilterPlan(**{section: (FilterGroup((RED, PLANE)),)}))
    panel.section_buttons[section].click()
    assert panel.condition_editors[section][0].text_input.text() == ""

    QTest.mouseClick(panel.group_mode_buttons[section, 0, "any"], Qt.MouseButton.LeftButton)
    window._poll_events()

    assert getattr(window.current_chain_result.evaluated_plan, section)[0].match_mode == "any"
    assert section not in panel.condition_editors
    assert panel.section_details[section].isVisible()


@pytest.mark.parametrize("from_wall", [False, True])
def test_enter_applies_a_staged_mode_and_ignores_an_unrelated_blank_editor(window, from_wall):
    panel = window.filter_panel
    apply(window, FilterPlan(include=(FilterGroup((RED, PLANE)),)))
    panel.put_condition("include", 0, SearchFilter("keyword", "boat"))
    panel.section_toggles["include"].click()
    button = panel.group_mode_buttons["include", 0, "any"]
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert [im.file_name for im in window.grid_view.images()] == ["red-plane.png"]

    panel.section_buttons["exclude"].click()
    target = window.grid_view if from_wall else button
    if not from_wall:
        panel.section_toggles["include"].click()
    target.setFocus()
    QTest.keyClick(target, Qt.Key.Key_Enter if from_wall else Qt.Key.Key_Return)
    window._poll_events()

    assert panel.applied.include[0].match_mode == "any"
    assert not panel.condition_editors
    assert not any(details.isVisible() for details in panel.section_details.values())
    assert {im.file_name for im in window.grid_view.images()} == {"red-car.png", "red-plane.png", "blue-boat.png", "blue-plane.png"}


def test_inline_edit_displays_each_condition_and_search_collapses_both_sides(window):
    panel = window.filter_panel
    panel.section_buttons["include"].click()
    editor = panel.condition_editors["include"][0]
    assert panel.section_boxes["include"].isAncestorOf(editor) and not editor.isWindow()
    editor.kind_combo.setCurrentIndex(editor.kind_combo.findData("keyword"))
    editor.text_input.setText("plane")
    editor.confirm_button.click()
    QApplication.processEvents()
    assert panel.condition_rows["include", 0, 0].isVisible()

    panel.section_buttons["include"].click()
    editor = panel.condition_editors["include"][0]
    editor.kind_combo.setCurrentIndex(editor.kind_combo.findData("orientation"))
    editor.confirm_button.click()
    QApplication.processEvents()
    assert panel.condition_rows["include", 0, 1].isVisible()
    assert panel.section_details["include"].isVisible()

    QTest.mouseClick(panel.section_buttons["exclude"], Qt.MouseButton.LeftButton)
    editor = panel.condition_editors["exclude"][0]
    editor.kind_combo.setCurrentIndex(editor.kind_combo.findData("keyword"))
    editor.text_input.setText("red")
    QTest.qWait(550)
    window._poll_events()
    assert len(window.grid_view.images()) == 4
    assert panel.apply_button.isVisible()

    QTest.keyClick(editor.text_input, Qt.Key.Key_Return)
    window._poll_events()
    assert not any(details.isVisible() for details in panel.section_details.values())
    assert [image.file_name for image in window.grid_view.images()] == ["blue-plane.png"]
