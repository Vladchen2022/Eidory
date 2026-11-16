from copy import deepcopy

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest

from test_filter_workflow import app, library, window
from test_creative_flow import make_project
from eidory.ui.project_board import ProjectBoardView, BoardImageItem


def board_project(w, images):
    pid, a, nodes = make_project(w)
    b = next(n for n in nodes if n.title == '地点')
    w.store.add_images_to_creative_node(a.id, [im.id for im in images[:2]])
    w.store.add_images_to_creative_node(b.id, [images[2].id])
    w.creative_flow.show_project_board()
    return pid, a, b, w.creative_flow.board_inspector


def test_board_has_inline_inspector_and_grade_changes_preserve_selection_geometry_and_zoom(window, library):
    w = window
    pid, a, b, inspector = board_project(w, library[2])
    board = w.project_board_view
    iid = library[2][0].id
    board.select_image_id(iid)
    assert inspector.scope.currentText() == a.title
    board.reset_view()
    board._image_items[iid].setPos(QPointF(721, 419))
    before = deepcopy(board.layout_payload())
    transform = board.transform()
    inspector.quick_grades['primary'].click()
    assert w.workflow_upgrade.state.decision(a.id, iid)['status'] == 'primary'
    assert board.selected_image_ids() == [iid]
    assert board.transform() == transform
    assert board.layout_payload() == before
    assert '主参考' in board._image_items[iid]._badges
    assert w.creative_flow.reference_page.currentWidget() is inspector.page
    assert not inspector.actions.isHidden()
    assert w.creative_flow.tray.isVisible() is False
    inspector.purpose.setCurrentIndex(inspector.purpose.findData('造型'))
    inspector.note.setPlainText('只参考轮廓')
    QTest.qWait(350)
    assert w.workflow_upgrade.state.decision(a.id, iid)['purpose'] == '造型'
    assert w.creative_workspace.store.reference_note(a.id, iid) == '只参考轮廓'
    w._save_current_board_layout_if_needed(force=True)
    w.creative_flow.show_planning()
    assert inspector.actions.isHidden()
    w.creative_flow.show_project_board()
    board.select_image_id(iid)
    assert inspector.grade.currentData() == 'primary'
    assert inspector.note.toPlainText() == '只参考轮廓'
    assert board._image_items[iid].pos() == QPointF(721,419)


def test_semantic_board_hides_node_reference_controls_when_switching_projects(window, library):
    w = window
    image = library[2][0]
    semantic_id = w.store.create_temporary_project('语义探针验收', [image.id], kind='semantic')
    board = w.project_board_view
    inspector = w.creative_flow.board_inspector
    tab = w.creative_flow.reference_index
    node_controls = (inspector.scope, *inspector.quick_grades.values(), inspector.scope_label,
                     inspector.purpose_label, inspector.purpose, inspector.note_label, inspector.note)

    w._open_project_sidebar_entry('temporary', semantic_id)
    board.select_image_id(image.id)
    assert w.right_tab_widget.isTabVisible(tab)
    w.right_tab_widget.setCurrentIndex(tab)
    assert all(widget.isHidden() for widget in node_controls)
    assert inspector.selection_label.text() == '已选 1 张'
    assert inspector.remove_button.isVisible() and inspector.remove_button.isEnabled()
    assert inspector.open_button.isVisible() and inspector.open_button.isEnabled()

    pid, node, _, _ = board_project(w, library[2])
    board.select_image_id(image.id)
    assert inspector.scope.currentData() == node.id
    assert all(not widget.isHidden() for widget in node_controls)
    assert inspector.quick_grades['primary'].isEnabled()

    w._open_project_sidebar_entry('temporary', semantic_id)
    board.select_image_id(image.id)
    assert all(widget.isHidden() for widget in node_controls)
    assert inspector.selection_label.text() == '已选 1 张'

    w._show_creative_board_for_node(w.store.creative_root_node_id(pid))
    board.select_image_id(image.id)
    assert inspector.quick_grades['primary'].isVisible() and inspector.quick_grades['primary'].isEnabled()


@pytest.mark.parametrize('kind', ['creative', 'semantic'])
def test_both_project_boards_show_the_moving_item_before_mouse_release(window, library, app, kind):
    images = library[2]
    if kind == 'creative':
        board_project(window, images)
    else:
        project_id = window.store.create_temporary_project('语义探针验收', [images[0].id], kind='semantic')
        window._open_project_sidebar_entry('temporary', project_id)
    board = window.project_board_view
    QTest.qWait(80)
    item = board._image_items[images[0].id]
    assert isinstance(item, BoardImageItem)
    original = QPointF(item.pos())
    start = board.mapFromScene(item.sceneBoundingRect().center())
    end = start + QPoint(70, 55)
    QTest.mousePress(board.viewport(), Qt.MouseButton.LeftButton, pos=start)
    try:
        QTest.mouseMove(board.viewport(), end)
        assert item.pos() != original
        assert item.opacity() == 1.0
    finally:
        QTest.mouseRelease(board.viewport(), Qt.MouseButton.LeftButton, pos=end)
    app.processEvents()
    assert window._save_current_board_layout_if_needed()
    window._board_writer.flush()
    saved = (window.store.get_creative_node_board_layout(window._current_board_node_id) if kind == 'creative'
             else window.store.get_temporary_project_board_layout(project_id))
    assert saved


def test_shared_image_requires_explicit_node_and_keeps_other_purposes(window, library):
    w = window
    pid, a, b, inspector = board_project(w, library[2])
    iid = library[2][0].id
    w.store.add_images_to_creative_node(b.id, [iid])
    w.workflow_upgrade.state.set_decision(b.id, iid, 'candidate', '空间')
    w._show_creative_board_for_node(w._current_board_node_id, force=True)
    w.project_board_view.select_image_id(iid)
    assert inspector.scope.currentData() is None
    assert not inspector.quick_grades['primary'].isEnabled()
    inspector.scope.setCurrentIndex(inspector.scope.findData(a.id))
    inspector.quick_grades['primary'].click()
    assert w.workflow_upgrade.state.decision(a.id, iid)['status'] == 'primary'
    assert w.workflow_upgrade.state.decision(b.id, iid) == {'node_id':b.id, 'image_id':iid,'status':'candidate','purpose':'空间'}
    inspector.scope.setCurrentIndex(inspector.scope.findData('all'))
    assert inspector.grade.currentData() is None
    inspector.quick_grades['unused'].click()
    assert w.workflow_upgrade.state.decision(b.id, iid)['status'] == 'unused'
    assert w.workflow_upgrade.state.decision(b.id, iid)['purpose'] == '空间'
    assert '主参考' not in w.project_board_view._image_items[iid]._badges


def test_batch_grades_apply_only_selected_references(window, library):
    w = window
    pid, a, b, inspector = board_project(w, library[2])
    ids = [im.id for im in library[2][:3]]
    for iid in (ids[0],ids[2]): w.project_board_view._image_items[iid].setSelected(True)
    inspector.quick_grades['primary'].click()
    assert w.workflow_upgrade.state.decision(a.id, ids[0])['status']=='primary'
    assert w.workflow_upgrade.state.decision(b.id, ids[2])['status']=='primary'
    assert w.workflow_upgrade.state.decision(a.id, ids[1])['status']=='candidate'
    assert not inspector.note.isEnabled()


def test_board_opens_reference_creation_with_selected_images_and_notes(window, library, app):
    w = window
    images = library[2]
    _, node, _, inspector = board_project(w, images)
    board = w.project_board_view
    board.select_image_ids([])
    assert inspector.generate_button.isHidden()
    board.select_image_id(images[0].id)
    inspector.note.setPlainText('借用轮廓')
    board.select_image_ids([images[0].id, images[2].id])
    assert inspector.generate_button.isVisible() and inspector.generate_button.isEnabled()
    inspector.generate_button.click()
    app.processEvents()
    panel = w.preview_ai.panel
    assert panel.mode == 'reference'
    assert panel.board == dict(kind='creative', project_id=node.project_id, node_id=w._current_board_node_id)
    references = {r['image_id']: r['instruction'] for r in panel.references.values()}
    assert references == {images[0].id: '借用轮廓', images[2].id: ''}
    assert not panel.start.isEnabled()
    panel.prompt.setPlainText('把两个元素画进同一个场景')
    assert panel.start.isEnabled()
    panel.close()
    assert set(board.selected_image_ids()) == set(references)
    assert w.center_result_stack.currentWidget() is board


def test_board_remove_button_and_undo_keep_reference_grade_and_original_file(window, library):
    w = window
    pid, a, b, inspector = board_project(w, library[2])
    image = library[2][0]
    w.project_board_view.select_image_id(image.id)
    inspector.quick_grades['primary'].click()
    inspector.purpose.setCurrentIndex(inspector.purpose.findData('光线'))
    inspector.note.setPlainText('保留用途说明')
    inspector.remove_button.click()
    assert image.id not in w.project_board_view._image_items
    assert w.store.get_image(image.id) is not None
    w.creative_workspace.board_buttons[2].click()
    assert image.id in w.project_board_view._image_items
    assert w.workflow_upgrade.state.decision(a.id, image.id)['status'] == 'primary'
    assert w.workflow_upgrade.state.decision(a.id, image.id)['purpose'] == '光线'
    assert w.creative_workspace.store.reference_note(a.id, image.id) == '保留用途说明'


def test_cancel_sections_preserves_locked_frames_geometry_notes_and_roundtrip(window, library):
    w = window
    board_project(w, library[2])
    board = w.project_board_view
    button = w.creative_workspace.board_buttons[1]
    assert board._section_items and button.isChecked()
    board._section_items[0].locked=True
    board._add_text('自定义便签',987,654)
    before=deepcopy(board.layout_payload())
    button.click()
    assert not board._section_items and not button.isChecked()
    assert board.layout_payload()['items']==before['items']
    assert board.layout_payload()['notes']==before['notes']
    assert board.undo_layout()
    assert board.layout_payload()['sections']==before['sections'] and button.isChecked()
    assert board.redo_layout() and not button.isChecked()
    iid=library[2][0].id
    board._image_items[iid].setPos(QPointF(813,742))
    w._save_current_board_layout_if_needed(force=True)
    w.creative_flow.show_planning(); w.creative_flow.show_project_board()
    assert not board._section_items
    assert board._image_items[iid].pos()==QPointF(813,742)


def test_project_board_entry_ignores_stale_search_result_mode(window, library):
    w = window
    pid, a, b, inspector = board_project(w, library[2])
    w.creative_flow.select_node(a.id)
    w.current_search_result_set_project_id = 999
    w.creative_flow.show_project_board()
    assert w.center_result_stack.currentWidget() is w.project_board_view
    assert w._current_board_node_id == w.store.creative_root_node_id(pid)


def test_primary_border_remains_visible_without_selection(window, library):
    w = window
    board_project(w, library[2])
    board=w.project_board_view
    iid=library[2][0].id
    board.set_reference_badges({iid:['物件','主参考']})
    item=board._image_items[iid]
    assert isinstance(item, BoardImageItem)
    bounds=item.sceneBoundingRect()
    image=QImage(500,500,QImage.Format.Format_ARGB32)
    image.fill(QColor('white'))
    p=QPainter(image)
    board.scene().render(p, image.rect(),bounds)
    p.end()
    red=BoardImageItem.PRIMARY_OUTLINE_COLOR
    assert any(image.pixelColor(x,1).name()==red.name() for x in range(30,470))
