from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QMessageBox, QPushButton
from types import SimpleNamespace
from unittest.mock import patch

from test_filter_workflow import app, apply, library, window
from test_creative_flow import make_project
from eidory.core.search_filters import FilterPlan, SearchFilter
from eidory.ui.main_window import PROJECT_LIST_ID_ROLE, PROJECT_LIST_KIND_ROLE
from eidory.core.llm_provider import InspirationTerm


def test_task_center_excludes_detached_results_and_can_discard_them(window):
    w = window
    repo = w.reference_generation.repo
    center = w.task_center

    def candidate(job_id, node):
        path = repo.root / 'candidates' / str(node.project_id) / (job_id + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(job_id.encode())
        repo.save({'id': job_id, 'state': 'ready', 'project_id': node.project_id,
                   'node_id': node.id, 'project_title': '交互验收', 'node_title': node.title,
                   'file_path': str(path), 'created_at': '2026-11-10T10:00:00+00:00'})
        return path

    deleted_pid, deleted_project_node, _ = make_project(w)
    removed_project_file = candidate('deleted-project', deleted_project_node)
    _, deleted_node, nodes = make_project(w)
    removed_node_file = candidate('deleted-node', deleted_node)
    intact_file = candidate('intact-node', next(n for n in nodes if n.title == '地点'))
    center.open(2)
    center.kind.setCurrentIndex(1)
    assert center.ai_table.rowCount() == 3

    with patch.object(QMessageBox, 'question', return_value=QMessageBox.StandardButton.Yes):
        w._delete_selected_creative_node()
        assert center.counts['references'][0] == 2
        w._delete_creative_project(deleted_pid)

    assert center.tabs.tabText(2) == 'AI 生图与编辑 · 待审 1'
    assert set(center.visible_jobs) == {'intact-node'}
    assert '见「全部状态」' in center.ai_summary.text()
    center.kind.setCurrentIndex(0)
    assert center.visible_jobs['deleted-project']['detached_reason'] == '原项目已删除'
    assert center.visible_jobs['deleted-node']['detached_reason'] == '原节点已删除'
    row = next(r for r in range(center.ai_table.rowCount())
               if center.ai_table.item(r, 0).data(Qt.ItemDataRole.UserRole) == 'deleted-project')
    center.ai_table.selectRow(row)
    assert not center.review.isEnabled() and center.discard.isEnabled()
    center.discard.click()
    discarded = repo.root / 'discarded' / str(deleted_pid) / removed_project_file.name
    assert repo.get('deleted-project')['state'] == 'discarded'
    assert not removed_project_file.exists() and discarded.read_bytes() == b'deleted-project'
    assert intact_file.exists() and removed_node_file.exists()
    assert center.discard.text() == '撤销放弃'
    center.discard.click()
    assert removed_project_file.read_bytes() == b'deleted-project'
    assert repo.get('deleted-project')['state'] == 'ready'
    assert center.counts['references'][0] == 1
    center.dialog.hide()


def project_item(w, pid):
    return next(w.temp_project_list.item(i) for i in range(w.temp_project_list.count())
                if w.temp_project_list.item(i).data(PROJECT_LIST_KIND_ROLE) == 'creative'
                and w.temp_project_list.item(i).data(PROJECT_LIST_ID_ROLE) == pid)


def test_picker_keyboard_requires_activation_and_escape_keeps_context(window, app):
    w = window
    pid, node, _ = make_project(w)
    chrome = w.workspace_chrome
    chrome.open_library()
    assert chrome.library_navigation.property("workspaceCurrent")
    QTest.mouseClick(chrome.project_navigation, Qt.MouseButton.LeftButton)
    assert chrome.project_picker.isVisible() and chrome.close_project_picker_button.text() == '关闭'
    assert chrome.library_navigation.property("workspaceCurrent") and w.collection_tree.isVisible()
    w.temp_project_list.setCurrentItem(project_item(w, pid))
    assert w.current_creative_project_id is None
    QTest.keyClick(w.temp_project_list, Qt.Key.Key_Escape)
    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id is None
    assert chrome.library_navigation.property("workspaceCurrent") and w.collection_tree.isVisible()
    chrome.project_navigation.setFocus()
    QTest.keyClick(chrome.project_navigation, Qt.Key.Key_Space)
    assert chrome.project_picker.isVisible()
    w.temp_project_list.setCurrentItem(project_item(w, pid))
    QTest.keyClick(w.temp_project_list, Qt.Key.Key_Return)
    assert w.current_creative_project_id == pid
    assert not chrome.project_picker.isVisible()
    assert chrome.project_navigation.property("workspaceCurrent") and w.creative_node_tree.isVisible()
    assert w.current_creative_node_id == node.id
    assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll
    chrome.project_navigation.click()
    assert chrome.project_picker.isVisible()
    assert not any(b.text() == '独立图库' for b in chrome.project_picker.findChildren(QPushButton))
    assert not chrome.current_project_button.isEnabled()
    chrome.close_project_picker_button.click()
    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id == pid and w.current_creative_node_id == node.id
    chrome.library_navigation.click()
    assert w.current_creative_project_id is None
    assert w.current_creative_node_id is None
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert chrome.library_navigation.property("workspaceCurrent") and w.collection_tree.isVisible()
    assert not chrome.stage_buttons[3].isEnabled()


def test_document_search_and_project_board_have_one_visible_entry(window, app):
    w = window
    _, node, nodes = make_project(w)
    flow, chrome = w.creative_flow, w.workspace_chrome
    flow.show_planning()
    visible = [b.text() for b in w.findChildren(QPushButton) if b.isVisible()]
    assert visible.count('用这 1 个关键词找参考') == 1
    assert visible.count('进入看板') == 1
    assert not chrome.header.isAncestorOf(chrome.node_board_button)
    assert not any(button.isVisible() for button in chrome.stage_buttons)
    assert w.generate_creative_details_button.isVisible()
    flow.change_target('core', query='旧找图关键词')
    flow.document_search.click()
    w._poll_events()
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert w.reference_generation.entry.isVisible() and w.reference_generation.entry.isEnabled()
    overview = flow.search_phrases.state(node).primary
    assert [condition.value for condition in w.filter_workflow.plan().positive_filters
            if condition.kind == 'semantic'] == [overview]
    assert not flow.target_area.isVisible()
    assert w.filter_panel.isVisible()
    assert all(field.isVisible() for field in w.filter_panel.quick_fields.values())
    assert not w.filter_panel.scope_bar.isVisible()
    assert all(box.isVisible() for box in w.filter_panel.section_boxes.values())
    assert not flow.search_options.isVisible()
    assert flow.search_brief.toolTip() == overview
    assert flow.search_brief.text().startswith("关键词：")
    assert w.store.get_creative_node(node.id).note == node.note
    images = w.grid_view.images()
    w.grid_view.select_image_ids([images[0].id])
    w.creative_workspace.collect_button.click()
    assert not chrome.node_board_button.isVisible()
    flow.search_back.click()
    chrome.node_board_button.click()
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert images[0].id in w.project_board_view._image_items
    assert w._current_board_node_id == node.id
    other = next(n for n in nodes if n.parent_id is not None and n.id != node.id)
    w.creative_node_tree.setCurrentItem(w._find_creative_node_tree_item(other.id))
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w._current_board_node_id == other.id and not w.project_board_view._image_items
    assert chrome.return_to_planning_button.isVisible()
    chrome.return_to_planning_button.click()
    assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll
    assert w.current_creative_node_id == other.id
    w.creative_node_tree.setCurrentItem(w._find_creative_node_tree_item(node.id))
    assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll
    assert w.current_creative_node_id == node.id


def test_project_commands_have_one_visible_home_and_new_project_still_works(window, app):
    w = window
    make_project(w)
    flow, chrome = w.creative_flow, w.workspace_chrome
    flow.show_overview()
    labels = [a.text() for a in w.workflow_upgrade.tools.menu().actions()]
    for name in ('主题与补充设定…', '方案版本…', '导出创作参考包…'):
        assert labels.count(name) == 1
    assert '功能准备检查…' not in labels  # Lives in Settings only.
    visible = [b.text() for b in w.findChildren(QPushButton) if b.isVisible()]
    for name in ('批量补全项目节点', '项目文案'):
        assert visible.count(name) == 1
        assert name not in labels
    assert not any('探索灵感' in name for name in visible + labels)
    assert not w.image_upscaler.result_button.isVisible()
    assert not w.preview_ai.entry.isVisible()
    w.open_creative_copy_button.click()
    assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll
    assert w.creative_content_tabs.currentIndex() == 1
    chrome.open_library()
    assert not w.image_upscaler.result_button.isVisible()
    assert not w.preview_ai.entry.isVisible()
    assert chrome.tasks_button.isVisible()
    for name in ('保存与恢复方案', '导出创作参考包', '导出创作参考包…', '整理项目看板', '项目看板 →'):
        assert name not in visible
    chrome.open_project_picker()
    chrome.new_project_button.click()
    assert chrome.project_type_picker.isVisible()
    chrome.create_node_project_button.click()
    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id is None
    assert flow.home_stack.currentWidget() is flow.start
    flow.start_brief.setPlainText('入口验收：海边的机器人维修间')
    flow.create_button.click()
    assert w.current_creative_project_id is not None
    assert flow.home_stack.currentWidget() is flow.overview


def test_semantic_project_is_a_separate_new_project_route(window):
    w = window
    pid, node, _ = make_project(w)
    chrome, cw = w.workspace_chrome, w.creative_workspace
    w.creative_flow.show_planning()
    w.creative_node_note_input.setPlainText('先保存这条手写设定')
    w.inspiration_brief_input.setPlainText('上一次探针草稿')

    chrome.open_project_picker()
    chrome.new_project_button.click()
    chrome.cancel_project_type_button.click()
    assert chrome.project_picker.isVisible()
    assert w.current_creative_project_id == pid
    chrome.new_project_button.click()
    chrome.create_inspiration_project_button.click()

    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id is None and w.current_creative_node_id is None
    assert w.center_result_stack.currentWidget() is cw.inspiration_scroll
    assert w.inspiration_brief_input.toPlainText() == ''
    assert chrome.project_context_label.isVisible()
    assert chrome.project_context_label.text() == '语义探针项目'
    assert chrome.project_navigation.property("workspaceCurrent") and not chrome.project_picker.isVisible()
    assert not w.creative_node_tree.isVisible() and not cw.navigation.isVisible()
    assert not w.open_creative_copy_button.isVisible()
    assert w.store.get_creative_node(node.id).note == '先保存这条手写设定'

    w.inspiration_brief_input.setPlainText('低光环境中的玻璃温室')
    terms = [InspirationTerm(title='温室玻璃', query='温室玻璃', reason='寻找透光结构')]
    w._show_inspiration_proposal(SimpleNamespace(terms=terms, questions=[], model_name='fixture'))
    images = w.store.list_images(limit=None)
    with patch.object(w.search_service, 'semantic_search', return_value=SimpleNamespace(images=images)):
        w.search_inspiration_button.click()
        w._poll_events()
    draft_id = w.inspiration_draft_project_id
    assert draft_id and w.store.get_inspiration_project(draft_id).brief == '低光环境中的玻璃温室'
    assert w.center_result_stack.currentWidget() is w.grid_view and w.current_result_mode == 'inspiration'
    assert cw.back_to_inspiration.isVisible() and w.save_temp_project_button.isVisible()
    assert not chrome.selection_bar.isVisible()
    semantic_id = w.semantic_workspace_id
    assert w.store.semantic_workspace_links()[draft_id] == semantic_id
    visible = w.grid_view.images()
    assert visible
    w.grid_view.select_image_ids([visible[0].id])
    w.save_temp_project_button.click()
    assert w.store.temporary_project_image_ids(semantic_id) == [visible[0].id]
    cw.back_to_inspiration.click()
    assert w.center_result_stack.currentWidget() is cw.inspiration_scroll
    assert w.inspiration_brief_input.toPlainText() == '低光环境中的玻璃温室'
    assert w.inspiration_draft_project_id == draft_id
    chrome.semantic_board_button.click()
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w._current_board_temp_project_id == semantic_id
    chrome.library_navigation.click()
    chrome.project_navigation.click()
    chrome.current_project_button.click()
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w._current_board_temp_project_id == semantic_id
    chrome.semantic_board_button.click()
    assert w.center_result_stack.currentWidget() is cw.inspiration_scroll
    chrome.open_project_picker()
    w._expand_project_sidebar_section("creative")
    w._refresh_project_sidebar()
    chrome._activate_project(project_item(w, pid))
    assert w.current_creative_project_id == pid
    assert w.current_creative_node_id == node.id
    assert w.center_result_stack.currentWidget() is cw.planning_scroll
    assert not cw.inspiration_scroll.isVisible()
    assert w.inspiration_draft_project_id == draft_id
    chrome.open_project_picker()
    w._expand_project_sidebar_section("temporary")
    w._refresh_project_sidebar()
    saved = next(w.temp_project_list.item(i) for i in range(w.temp_project_list.count())
                 if w.temp_project_list.item(i).data(PROJECT_LIST_KIND_ROLE) == "temporary"
                 and w.temp_project_list.item(i).data(PROJECT_LIST_ID_ROLE) == semantic_id)
    chrome._activate_project(saved)
    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id is None
    assert w.inspiration_draft_project_id == draft_id
    assert w.center_result_stack.currentWidget() is cw.inspiration_scroll


def test_current_project_shortcut_resumes_search_and_board(window):
    w = window
    pid, node, _ = make_project(w)
    chrome = w.workspace_chrome
    w.creative_flow.show_planning()
    w.creative_flow.document_search.click()
    w._poll_events()
    image = w.grid_view.images()[0]
    w.grid_view.select_image_ids([image.id])
    chrome.library_navigation.click()
    chrome.library_navigation.click()  # An extra click in the library must not forget the project.
    w._set_project_sidebar_expanded_section("temporary")
    w._refresh_project_sidebar()
    chrome.project_navigation.click()
    assert chrome.current_project_button.isEnabled()
    chrome.current_project_button.click()
    w._poll_events()
    assert not chrome.project_picker.isVisible()
    assert w.current_creative_project_id == pid
    assert w.current_creative_node_id == node.id
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert w.grid_view.selected_image_ids() == [image.id]
    w.creative_flow.search_back.click()
    chrome.node_board_button.click()
    assert w._current_board_node_id == node.id
    chrome.library_navigation.click()
    chrome.project_navigation.click()
    chrome.current_project_button.click()
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w.current_creative_node_id == w._current_board_node_id == node.id


def test_legacy_probe_board_leaves_creative_context_and_opens_its_own_images(window):
    w = window
    pid, node, _ = make_project(w)
    w.creative_flow.show_planning()
    images = w.grid_view.images()
    chosen = images[-1]
    legacy = w.store.create_temporary_project('旧语义探针', [chosen.id], kind='semantic')

    w._open_project_sidebar_entry('temporary', legacy)
    assert w.current_creative_project_id is None
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w.workspace_chrome.project_context_label.text() == '语义探针项目：旧语义探针'
    assert not w.creative_node_tree.isVisible()
    assert not w.workflow_upgrade.project_commands.isVisible()

    w.workspace_chrome.stage_buttons[1].click()
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert [im.id for im in w.grid_view.images()] == [chosen.id]

    w._open_project_sidebar_entry('creative', pid)
    assert w.current_creative_node_id == node.id
    assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll


def test_library_context_menu_collects_into_previous_board_node(window, app):
    w = window
    pid, other, nodes = make_project(w)
    location = next(node for node in nodes if node.title == '地点')
    chrome = w.workspace_chrome
    w.creative_node_tree.setCurrentItem(w._find_creative_node_tree_item(location.id))
    chrome.node_board_button.click()
    assert w._current_board_node_id == location.id
    chrome.library_navigation.click()
    chrome.library_navigation.click()
    plan = FilterPlan(quick_exclude=SearchFilter('filename', 'boat'))
    apply(w, plan)
    images = w.grid_view.images()
    assert len(images) == 3
    app.processEvents()

    class CollectMenu(QMenu):
        def exec(self, *_):
            submenu = next(menu for menu in self._eidory_submenus if menu.title() == '创作节点项目')
            action, = submenu.actions()
            assert action.text() == '存入「交互验收 / 地点」'
            assert action.isEnabled()
            return action

    with patch('eidory.ui.main_window.QMenu', CollectMenu):
        grid = w.grid_view
        QTest.mouseClick(grid.viewport(), Qt.MouseButton.RightButton, pos=grid._rects[0].center())
        app.processEvents()
        assert w.store.creative_node_image_ids(location.id) == [images[0].id]
        grid.select_image_ids([image.id for image in images])
        QTest.mouseClick(grid.viewport(), Qt.MouseButton.RightButton, pos=grid._rects[1].center())
        app.processEvents()

    assert w.current_creative_project_id is None and w.current_creative_node_id is None
    assert w.center_result_stack.currentWidget() is w.grid_view
    assert w.filter_workflow.plan() == plan.with_grouped_quick_filters()
    assert w.store.creative_node_image_ids(other.id) == []
    assert w.store.creative_node_image_ids(location.id) == [image.id for image in images]
    w.grid_view.setFocus()
    w.edit_history.undo()
    assert w.store.creative_node_image_ids(location.id) == [images[0].id]
    w.edit_history.redo()

    chrome.project_navigation.click()
    chrome.current_project_button.click()
    assert w.current_creative_project_id == pid
    assert w._current_board_node_id == location.id
    assert set(w.project_board_view._image_items) == {image.id for image in images}

    chrome.library_navigation.click()
    w.store.delete_creative_node(location.id)
    menu = w._build_grid_context_menu(selected_images=images, context_image=images[0])
    assert all(action.text() != '创作节点项目' for action in menu.actions())


def test_task_center_uses_one_window_and_settings_are_split(window):
    w = window
    center = w.task_center
    w.workspace_chrome.open_global_panel(3)
    w.image_upscaler.open_tasks()
    assert center.tabs.currentIndex() == 1
    assert center.upscale_placeholder.isAncestorOf(w.image_upscaler.tasks)
    center.tabs.setCurrentIndex(2)
    assert center.ai_table.isVisible()
    assert {w.settings_categories.tabText(i) for i in range(w.settings_categories.count())} == {
        "外观", "模型", "图库维护", "备份与迁移", "MCP"}
    backup = w.settings_sections["backup"].parentWidget()
    assert backup.isAncestorOf(w.workspace_migration_button)
    assert backup.isAncestorOf(w.backup_database_button)
    center.dialog.hide()
    w.workspace_chrome.open_global_panel(4)
    assert w.settings_categories.isVisible()
    w.settings_categories.setCurrentIndex(3)
    assert w.workspace_migration_button.isVisible()
    w.workspace_chrome._dialogs[4].hide()


def test_picker_mouse_click_can_rebuild_project_rows_safely(window, app):
    w = window
    pid, node, _ = make_project(w)
    chrome = w.workspace_chrome
    for _ in range(3):
        chrome.open_library()
        chrome.open_project_picker()
        app.processEvents()
        target = project_item(w, pid)
        w.temp_project_list.scrollToItem(target)
        QTest.mouseClick(w.temp_project_list.viewport(), Qt.MouseButton.LeftButton,
                         pos=w.temp_project_list.visualItemRect(target).center())
        app.processEvents()
        assert not chrome.project_picker.isVisible()
        assert w.current_creative_project_id == pid
        assert w.current_creative_node_id == node.id
        assert w.center_result_stack.currentWidget() is w.creative_workspace.planning_scroll
