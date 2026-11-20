"""Regression coverage for end-user workflows, using only temporary libraries."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QMessageBox
import pytest

from eidory.core.exporter import export_images_to_directory
from eidory.core.filter_engine import threshold_matches
from eidory.core.image_upscale import ImageReplacement, digest
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.ui.compare_dialog import ImageCompareDialog
from eidory.ui.main_window import TagPickerDialog
from test_creative_flow import make_project
from test_filter_workflow import PLANE, app, apply, library, window


def test_import_replaces_and_restores_exact_bytes_using_same_library_record(window, library, tmp_path):
    _, store, images = library
    image = images[0]
    source = Path(image.file_path)
    old = digest(source)
    candidate = tmp_path / "incoming.png"
    Image.new("RGB", (40, 120), "yellow").save(candidate)
    store.add_tags_to_images([image.id], ["保留"])
    assert window._replace_existing_image_from_import(image, candidate) == image.id
    assert digest(candidate) == digest(source)
    assert store.get_image_tags(image.id) == ["保留"]
    assert (store.get_image(image.id).width, store.get_image(image.id).height) == (40, 120)
    entry, = store.trash_images_for_display()
    assert digest(entry.file_path) == old
    replacement = ImageReplacement(store, library[0])
    replacement.recover()
    assert digest(source) == digest(candidate)
    replacement.restore_from_recycle(entry.id, image.id, str(source), digest(source))
    assert digest(source) == old and store.count_trash() == 0


@pytest.mark.parametrize("choice,imported", [(QMessageBox.StandardButton.Yes, True),
                                            (QMessageBox.StandardButton.No, False)])
def test_failed_replacement_leaves_files_intact_and_respects_import_choice(window, library, tmp_path, choice, imported):
    _, store, images = library
    image = images[0]
    before = digest(image.file_path)
    candidate = tmp_path / "new.png"
    Image.new("RGB", (68, 40), "pink").save(candidate)
    path = str(candidate)
    match = SimpleNamespace(image=image)
    with patch.object(window, "_ask_near_duplicate_decision", return_value=("replace", match)), \
         patch.object(window.image_upscaler.replacements, "_finish", side_effect=OSError("disk full")), \
         patch.object(QMessageBox, "question", return_value=choice) as question:
        accepted, skipped, replaced, count = window._resolve_near_duplicate_decisions([path], {path: [match]})
    assert question.call_args.args[-1] == QMessageBox.StandardButton.No
    assert accepted == ([path] if imported else [])
    assert skipped == (set() if imported else {path}) and count == int(not imported)
    assert replaced == [] and digest(image.file_path) == before and store.count_trash() == 0


@pytest.mark.parametrize("strength", [0, 50, 100])
def test_weak_semantic_scope_can_return_nothing(library, strength):
    ranked = [replace(img, score=score) for img, score in zip(library[2], [.145, .164, .181, .193])]
    assert threshold_matches(SearchFilter("semantic", "船", strength), ranked) == []


def test_import_rename_failure_keeps_original_catalog_and_candidate(library, tmp_path):
    paths, store, images = library
    image = images[0]
    incoming = tmp_path / "new.png"
    Image.new("RGB", (70, 65), "red").save(incoming)
    before, new = digest(image.file_path), digest(incoming)
    with patch("eidory.core.image_upscale.os.replace", side_effect=OSError("无法写入目标")):
        with pytest.raises(OSError, match="无法写入目标"):
            ImageReplacement(store, paths).replace_import(image, incoming)
    assert digest(image.file_path) == before and digest(incoming) == new
    assert store.count_trash() == 0 and store.get_image(image.id) == image


def test_export_partial_shows_real_missing_and_copy_failure(window, library, tmp_path):
    _, _, images = library
    missing = replace(images[0], is_missing=True)
    target = tmp_path / "export"
    from shutil import copy2

    def copy(source, destination):
        if source == Path(images[1].file_path):
            destination.write_bytes(b"incomplete")
            raise OSError("测试写入失败")
        return copy2(source, destination)

    with patch("eidory.core.exporter.shutil.copy2", side_effect=copy):
        result = export_images_to_directory([missing, images[1], images[2]], target)
    assert (result.skipped_missing, result.failed, result.copied) == (1, 1, 1)
    assert [file.name for file in target.iterdir()] == [images[2].file_name]
    window._handle_export_done(("选中图片导出", result))
    box = next(box for box in window.findChildren(QMessageBox) if "部分导出" in box.text())
    assert missing.file_name in box.detailedText()
    assert images[1].file_name in box.detailedText() and "测试写入失败" in box.detailedText()
    box.close()


def test_task_counter_opens_exact_set_and_paused_is_separate(window):
    center = window.task_center
    jobs = [dict(id=state, state=state, origin="preview") for state in ("ready", "paused", "failed", "interrupted", "running")]
    with patch.object(window.preview_ai.repo, "all", return_value=jobs):
        center.refresh_references()
        assert center.counts["ai"] == (1, 2)
        center.count_buttons[1].click()
        assert center.tabs.currentIndex() == 2 and set(center.visible_jobs) == {"failed", "interrupted"}
        center.ai_summary.linkActivated.emit("4")
        assert set(center.visible_jobs) == {"paused"}
        center.count_buttons[0].click()
        assert set(center.visible_jobs) == {"ready"}
    center.dialog.hide()


def test_search_presents_final_wall_once(window):
    apply(window, FilterPlan((FilterGroup((PLANE,)),)))
    grid = window.grid_view
    selected = grid.images()[-1].id
    grid.select_image_ids([selected])
    result = window.current_chain_result
    with patch.object(grid, "set_images", wraps=grid.set_images) as redraw:
        window._handle_search_chain_done(filters=(PLANE,), result=result)
    assert redraw.call_count == 1 and grid.selected_image_ids() == [selected]
    assert str(len(grid.images())) in window.filter_panel.result_label.text()


def test_linked_compare_keeps_viewport_while_switching_candidate(window, library, app):
    with patch("eidory.ui.compare_dialog.BoardImageLoader.request"):
        dialog = ImageCompareDialog(library[2], parent=window)
        dialog.show()
        app.processEvents()
        frame = QImage(1600, 1000, QImage.Format.Format_RGB32)
        frame.fill(Qt.GlobalColor.gray)
        for index in (0, 1):
            dialog.loaded((index, dialog.generation[index]), frame, "")
        base, candidate = dialog.views
        base.set_zoom_factor(16)
        base._center_on_ratio((.6, .54))
        center = base._current_center_ratio()
        dialog.choices[1].setCurrentIndex(2)
        dialog.loaded((1, dialog.generation[1]), frame, "")
        assert candidate.zoom_factor == base.zoom_factor and not candidate.fit_to_window
        assert candidate._current_center_ratio() == pytest.approx(center, abs=.01)
        assert base._current_center_ratio() == pytest.approx(center, abs=.01)
        dialog.link.setChecked(False)
        dialog.choices[1].setCurrentIndex(3)
        dialog.loaded((1, dialog.generation[1]), frame, "")
        assert candidate.fit_to_window and not base.fit_to_window
        dialog.fit()
        assert base.fit_to_window and candidate.fit_to_window
        dialog.close()


def test_partial_tag_displays_selected_counts_and_adds_only_missing(window, library):
    _, store, images = library
    ids = [im.id for im in images[:3]]
    store.add_tags_to_images(ids[:2], ["创作可能有用"])
    window.grid_view.set_images(images, selected_image_ids=ids)
    def inspect(picker):
        picker.search_input.setText("创作可能")
        assert "已加 2/3" in picker.tag_list.item(0).text()
        picker._apply_current()
        assert "已加 3/3" in picker.tag_list.item(0).text()
        picker._apply_current()
    with patch.object(TagPickerDialog, "exec", inspect):
        window._tag_panel_pick_tags()
    assert store.tag_counts_for_images(ids)["创作可能有用"] == 3


def test_saved_search_marks_changed_and_clears_association(window):
    plan = FilterPlan((FilterGroup((PLANE,)),))
    apply(window, plan)
    with patch("eidory.ui.main_window.QInputDialog.getText", return_value=("飞机预设", True)):
        saved_id = window._save_current_view()
    assert window.save_search_button.toolTip() == "当前预设：飞机预设"
    apply(window, FilterPlan((FilterGroup((SearchFilter("filename", "red"),)),)))
    assert "已修改" in window.save_search_button.text()
    window._load_saved_view(saved_id)
    window._poll_events()
    assert window.save_search_button.toolTip() == "当前预设：飞机预设"
    window.filter_panel.clear_button.click()
    window._poll_events()
    assert "飞机预设" not in window.save_search_button.toolTip()
    assert window.current_saved_view_id is None


def test_project_picker_names_the_actual_return_destination(window):
    chrome = window.workspace_chrome
    chrome.open_project_picker()
    assert chrome.current_project_button.isHidden()
    chrome.project_picker.hide()
    project_id, _, _ = make_project(window)
    title = window.store.get_creative_project(project_id).title
    chrome.open_library()
    chrome.open_project_picker()
    assert chrome.current_project_button.isVisible()
    assert title in chrome.current_project_button.text()
    chrome.current_project_button.click()
    assert window.current_creative_project_id == project_id
