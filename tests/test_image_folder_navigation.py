from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog

from test_filter_workflow import app, library, window
from eidory.core.scanner import ImageScanner
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter


def file_action(menu):
    submenu = next(child for child in menu._eidory_submenus if child.title() == "文件与导出")
    return next(action for action in submenu.actions() if action.data() == "enter_collection")


def test_mcp_wall_preserves_gallery_filters_scroll_and_selection(window, library):
    _, store, images = library
    directory = Path(images[0].file_path).parent
    for index in range(32):
        Image.new("RGB", (100, 130), "gray").save(directory / f"reference-{index:02}.png")
    ImageScanner(store, window.thumbnailer).scan_folder(str(directory))
    plan = FilterPlan(include=(FilterGroup((SearchFilter("filename", "reference"),)),))
    window.filter_workflow.apply(plan)
    window._poll_events()
    gallery = window.grid_view
    gallery.set_thumbnail_size(325)
    original = gallery.images()
    gallery.select_image_id(original[-1].id)
    QTest.qWait(gallery._scroll_restore_timer.interval() + 50)
    scrollbar = gallery.verticalScrollBar()
    scrollbar.setValue(scrollbar.value() - 80)
    scroll = scrollbar.value()
    assert scroll > 0

    controller = window.library_mcp
    controller.show_results(list(reversed(images)))
    assert not window.filter_panel.isVisible()
    page = controller.results_page
    assert window.center_result_stack.currentWidget() is page
    assert page.grid.images() == list(reversed(images))
    assert window._preview_images_for(images[0]) == list(reversed(images))
    window._sync_preview_selection(images[1])
    assert controller.selected_ids() == [images[1].id]
    controller.show_results(images[:2])
    page.return_button.click()
    QTest.qWait(gallery._scroll_restore_timer.interval() + 50)

    assert window.center_result_stack.currentWidget() is gallery
    assert window.filter_panel.isVisible()
    assert window.filter_workflow.plan() == plan
    assert gallery.images() == original
    assert gallery.selected_image_ids() == [original[-1].id]
    assert scrollbar.value() == scroll


def test_context_command_opens_folder_and_locates_later_page(window, library):
    _, store, images = library
    parent = store.create_collection("作品")
    child = store.create_collection("角色", parent_id=parent)
    store.assign_images_to_collection([im.id for im in images], child)
    target = sorted(images, key=lambda im: im.file_name)[-1]
    # Redundant parent membership must not require a folder chooser.
    store.assign_images_to_collection([target.id], parent)
    window._refresh_collections()
    window.page_size = 2
    window._set_combo_to_data(window.sort_combo, "name")
    window._set_combo_to_data(window.sort_order_combo, "asc")
    window.filter_workflow.set_plan(FilterPlan(
        (FilterGroup((SearchFilter("keyword", "not-in-this-folder"),)),),
        (FilterGroup((SearchFilter("keyword", "red"),)),),
    ))
    window.filter_workflow.scope = {"kind": "snapshot", "image_ids": [target.id], "label": "固定结果"}
    window.result_excluded_image_ids.add(target.id)
    window._set_combo_to_data(window.status_filter_combo, "favorite")
    window.grid_view.set_images([target], selected_image_ids=[target.id])
    menu = window._build_grid_context_menu(selected_images=[target], context_image=target)
    action = file_action(menu)
    with patch.object(window, "_build_grid_context_menu", return_value=menu), \
            patch.object(menu, "exec", return_value=action), \
            patch("eidory.ui.main_window.QInputDialog.getItem") as choose:
        window._show_grid_context_menu(target, QPoint())
    choose.assert_not_called()
    assert window._selected_collection_id() == child
    assert not window.search_filters and not window.result_exclusion_filters
    assert not window.result_excluded_image_ids
    assert window.filter_workflow.scope == {"kind": "sidebar"}
    assert window.grid_view.selected_image_ids() == [target.id]
    assert [im.file_name for im in window.grid_view.images()] == sorted(im.file_name for im in images)
    assert window.center_result_stack.currentWidget() is window.grid_view
    assert window.workspace_chrome.library_navigation.property("workspaceCurrent")
    assert window.collection_tree.currentItem().parent().isExpanded()


@pytest.mark.parametrize('manual_order', [False, True])
def test_scrolled_search_round_trip_loads_folder_and_restores_search(window, library, manual_order):
    _, store, images = library
    directory = Path(images[0].file_path).parent
    for index in range(24):
        Image.new('RGB', (100, 130), 'gray').save(directory / f'scene-{index:02}.png')
    scan = ImageScanner(store, window.thumbnailer).scan_folder(str(directory))
    target = next(im for im in store.images_by_ids(scan.image_ids) if im.file_name == 'scene-23.png')
    folder = store.create_collection('目标文件夹')
    members = [*images[:3], target]
    store.assign_images_to_collection([im.id for im in members], folder)
    window._refresh_collections()
    window.page_size = 2
    window._set_combo_to_data(window.sort_combo, 'name')
    window._set_combo_to_data(window.sort_order_combo, 'asc')
    plan = FilterPlan(include=(FilterGroup((SearchFilter('keyword', 'images'),)),),
                      exclude=(FilterGroup((SearchFilter('filename', 'red-car'),)),))
    window.filter_workflow.apply(plan)
    window._poll_events()
    assert target.id in {im.id for im in window.grid_view.images()}
    if manual_order:
        results = window.grid_view.images()
        reordered = [*reversed(results[:-1]), results[-1]]
        window._set_manual_result_order(reordered)
        window.grid_view.set_images(reordered)
    window.grid_view.set_thumbnail_size(325)
    window.grid_view.select_image_id(target.id)
    wall = window.grid_view
    scrollbar = wall.verticalScrollBar()
    scrollbar.setValue(scrollbar.value() - (57 if manual_order else 300))
    original_scroll = scrollbar.value()
    original_order = [image.id for image in wall.images()]
    assert original_scroll > 0

    queued = []

    def enqueue(task, *, name):
        assert name == 'search-gallery'
        queued.append(task)
        return True

    with patch.object(window, '_start_background_task', side_effect=enqueue):
        window._enter_image_collection(target)
        # The real executor cancels any queued gallery job when a new one arrives.
        assert len(queued) == 1
        queued[0]()
        # Revealing an image near the end may legitimately request another page.
        for more in queued[1:]:
            more()

    assert window.grid_view.selected_image_ids() == [target.id]
    assert {im.id for im in window.grid_view.images()} == {im.id for im in members}
    assert window._selected_collection_id() == folder
    assert not window._loading_more_images
    assert window.statusBar().currentMessage() == '已加载 4 张'
    assert window.filter_panel.undo_button.text() == '返回搜索结果'

    # Browsing the folder can change the current selection before returning.
    wall.select_image_id(members[0].id)
    searches = []
    with patch.object(window, '_start_background_task', side_effect=lambda task, **_: searches.append(task) or True):
        window.filter_panel.undo_button.click()
        assert window.filter_workflow.plan() == plan
        assert wall.selected_image_ids() != [target.id]
        searches.pop()()
        window._poll_events()

    QTest.qWait(wall._scroll_restore_timer.interval() + 40)
    assert [im.id for im in wall.images()] == original_order
    assert wall.selected_image_ids() == [target.id]
    # If the returned viewport is taller, its last valid offset may be smaller.
    assert scrollbar.value() == min(original_scroll, scrollbar.maximum())
    if not manual_order:
        assert scrollbar.value() == original_scroll
    assert window._selected_collection_id() is None
    assert window.filter_panel.undo_button.text() == '撤销'


def test_uncategorized_and_multi_folder_choice_cancel(window, library):
    _, store, images = library
    target = images[0]
    window._enter_image_collection(target)
    assert window._selected_virtual_filter() == "uncategorized"
    assert window.grid_view.selected_image_ids() == [target.id]
    first = store.create_collection("参考一")
    second = store.create_collection("参考二")
    store.assign_images_to_collection([target.id], first)
    store.assign_images_to_collection([target.id], second)
    window._refresh_collections()
    before = window._current_view_payload()
    with patch("eidory.ui.collection_picker.CollectionPickerDialog.exec", return_value=QDialog.DialogCode.Rejected):
        window._enter_image_collection(target)
    assert window._current_view_payload() == before

    def choose_second(dialog):
        item = dialog.tree.topLevelItem(1)
        assert item.data(0, Qt.ItemDataRole.UserRole) == second
        dialog.tree.setCurrentItem(item)
        return QDialog.DialogCode.Accepted

    with patch("eidory.ui.collection_picker.CollectionPickerDialog.exec", new=choose_second):
        window._enter_image_collection(target)
    assert window._selected_collection_id() == second
    assert window.grid_view.selected_image_ids() == [target.id]


def test_folder_action_requires_a_single_image(window, library):
    images = library[2]
    for selection, context, enabled in [([], None, False), ([images[0]], images[0], True), (images[:2], images[0], False)]:
        menu = window._build_grid_context_menu(selected_images=selection, context_image=context)
        assert file_action(menu).isEnabled() == enabled


@pytest.mark.parametrize("sort_key", ["name", "imported", "modified", "width", "height", "pixels", "file_size", "duration", "default"])
@pytest.mark.parametrize("descending", [False, True])
def test_folder_position_matches_gallery_order(library, sort_key, descending):
    _, store, images = library
    folder = store.create_collection("测试目录")
    store.assign_images_to_collection([im.id for im in images[:3]], folder)
    for collection_id, virtual_filter in [(folder, None), (None, "uncategorized")]:
        ordered = store.list_images(collection_id=collection_id, virtual_filter=virtual_filter,
                                    sort_key=sort_key, sort_desc=descending, limit=None)
        for index, image in enumerate(ordered):
            assert store.image_position_in_collection(image.id, collection_id,
                                                      sort_key=sort_key, sort_desc=descending) == index
    assert store.image_position_in_collection(images[-1].id, folder) is None
