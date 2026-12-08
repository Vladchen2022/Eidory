"""Regression coverage for busy workspaces and persisted results."""
import json
import threading
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QTreeWidget
import pytest

from eidory.core.ai_vision import AI_VISION_ANALYSIS_CHARACTER, ai_vision_prompt_version
from eidory.core.vector_index import VectorIndex
from eidory.ui.main_window import MainWindow
from test_board_inspector import board_project
from test_filter_workflow import app, library, window
from test_performance_upgrade import wait_until


def test_scoped_vision_counts_match_individual_rules_and_deduplicate(library):
    _, store, images = library
    parent = store.create_collection('parent')
    child = store.create_collection('child', parent_id=parent)
    store.assign_images_to_collection([images[0].id, images[1].id], parent)
    store.assign_images_to_collection([images[1].id, images[2].id], child)
    for identifier in (parent, child):
        store.set_ai_vision_collection_rule(identifier, mode='include')
    kw = dict(provider_name='test', model_name='model', prompt_version='p1')
    store.mark_ai_vision_processing(image_id=images[0].id, **kw)
    store.mark_ai_vision_processing(image_id=images[2].id, **{**kw, 'prompt_version':'old'})
    total, rules = store.ai_vision_stats_snapshot(**kw)
    assert total == store.ai_vision_stats(**kw)
    assert (total['total'], total['processing'], total['stale'], total['pending']) == (3, 1, 1, 1)
    assert {r['path'] for r in rules} == {'parent', 'parent / child'}
    for r in rules:
        assert r['stats'] == store.ai_vision_rule_stats(
            collection_id=r['collection_id'], include_descendants=r['include_descendants'], **kw)
    character_total, rules = store.ai_vision_stats_snapshot(
        **{**kw, 'prompt_version':ai_vision_prompt_version(AI_VISION_ANALYSIS_CHARACTER)},
        analysis_type=AI_VISION_ANALYSIS_CHARACTER)
    assert character_total['total'] == 0 and not rules
    assert all(store.count_images_for_virtual_filter(k) == v for k, v in store.virtual_image_filter_counts().items())


def test_invalid_embeddings_do_not_prevent_searching_valid_records(library):
    _, store, images = library
    options = dict(model_name='test', model_revision='1', embedding_dim=2)
    with store.connect() as conn:
        conn.executemany("""INSERT INTO embeddings(image_id, model_name, model_revision, embedding_dim,
            vector_blob, status, created_at, updated_at) VALUES(?, 'test', '1', 2, ?, 'ready', '', '')""",
            ((images[0].id, np.array([3,4], np.float32).tobytes()),
             (images[1].id, b'\x00'), (images[2].id, np.array([np.nan,0], np.float32).tobytes())))
    index = VectorIndex(store, **options)
    result = index.search(np.array([3,4], np.float32), 3)
    assert [i for i, _ in result] == [images[0].id]
    assert result[0][1] == pytest.approx(1)


def test_vision_rule_view_keeps_folder_hierarchy_and_selection(app, library):
    _, store, _images = library
    root = store.create_collection("参考")
    child = store.create_collection("环境", root)
    leaf = store.create_collection("城市", child)
    store.set_ai_vision_collection_rule(leaf, mode="include")
    _, rules = store.ai_vision_stats_snapshot(provider_name="test", model_name="model")
    tree = QTreeWidget()
    tree.setColumnCount(5)
    MainWindow._update_vision_rule_stats(tree, rules)
    top = tree.topLevelItem(0)
    selected = top.child(0).child(0)
    assert top.text(0) == "参考" and top.data(0, Qt.ItemDataRole.UserRole) is None
    assert selected.data(0, Qt.ItemDataRole.UserRole) == leaf
    top.setExpanded(True)
    tree.setCurrentItem(selected)
    MainWindow._update_vision_rule_stats(tree, rules)
    assert top.isExpanded() and tree.currentItem() is selected


def test_idle_upscale_does_not_load_history_and_latest_retry_controls_notice(window, library):
    controller = window.image_upscaler
    controller.timer.stop()
    repo = controller.repo
    jobs, _ = repo.enqueue([im.id for im in library[2][:2]], 2, 'http://127.0.0.1:8188')
    for job in jobs:
        repo.save({**job, 'state':'discarded'})
    with patch.object(repo, 'all', side_effect=AssertionError('idle poll parsed history')):
        controller.poll()
    assert controller.batch_notice is None
    repo.save({**jobs[0], 'state':'failed'})
    retried, _ = repo.enqueue([jobs[0]['image_id']], 2, jobs[0]['url'], retry_of=jobs[0]['id'])
    window.store.set_setting('upscale.queue_paused', '1')
    controller.poll()
    assert controller.batch_notice is None
    repo.save({**retried[0], 'state':'failed'})
    controller.poll()
    assert controller.batch_notice is not None
    controller.batch_notice.reject()
    controller.poll()
    assert controller.batch_notice is None


def test_gallery_does_not_read_superseded_folders_when_workers_busy(window, library):
    w = window
    images = library[2]
    release = threading.Event()
    calls = []
    def load(**kwargs):
        mode = kwargs['folder_path_prefix']
        calls.append(mode)
        return [images[int(mode) % len(images)]]
    def start(target, **kwargs):
        return MainWindow._start_background_task(w, target, **kwargs)
    try:
        with patch.object(w, '_start_background_task', side_effect=start), \
                patch.object(w.store, 'list_images', side_effect=load), \
                patch.object(w, '_selected_folder_path_prefix', side_effect=(str(i) for i in range(20))):
            for _ in range(2):
                start(lambda: release.wait(3), name='search-test-blocker')
            for _ in range(20):
                w._gallery_request(append=False)
            release.set()
            wait_until(lambda: not w._loading_more_images)
            assert calls == ['19']
            assert [im.id for im in w.grid_view.images()] == [images[19 % len(images)].id]
    finally:
        release.set()


def test_board_navigation_and_exit_use_latest_layout_while_writer_is_busy(window, library):
    w = window
    _, _, _, _ = board_project(w, library[2])
    w._board_writer.flush()
    node_id = w._current_board_node_id
    image_id = library[2][0].id
    release, entered = threading.Event(), threading.Event()
    writes = []
    save = w.store.save_creative_node_board_layout
    def slow_save(key, payload):
        entered.set()
        if not release.wait(3):
            raise TimeoutError('test release missing')
        writes.append(json.loads(payload)['items'][str(image_id)]['x'])
        save(key, payload)
    with patch.object(w.store, 'save_creative_node_board_layout', side_effect=slow_save):
        try:
            for x in (910, 920, 930):
                w.project_board_view._image_items[image_id].setPos(x, 700)
                w._mark_current_board_layout_dirty()
                w._autosave_current_board_layout()
                assert entered.wait(2)
            w._show_gallery_view()
            w._show_current_creative_board()
            assert w.project_board_view._image_items[image_id].pos().x() == 930
            ticks = []
            QTimer.singleShot(5, lambda: ticks.append(True))
            QTimer.singleShot(65, release.set)
            w.close()
            assert not w._shutdown_ready and not release.is_set()
            wait_until(lambda: w._shutdown_ready)
            assert ticks and writes == [910, 930]
        finally:
            release.set()
    assert json.loads(w.store.get_creative_node_board_layout(node_id))['items'][str(image_id)]['x'] == 930


def test_board_save_failure_is_retriable_without_losing_the_latest_payload(window, library):
    w = window
    board_project(w, library[2])
    w._board_writer.flush()
    node_id = w._current_board_node_id
    image_id = library[2][0].id
    with patch.object(w.store, 'save_creative_node_board_layout', side_effect=OSError('test write failure')):
        w.project_board_view._image_items[image_id].setPos(875, 700)
        assert w._save_current_board_layout_if_needed(force=True)
        wait_until(lambda: bool(w._board_writer.status()[1]))
        assert w._creative_node_board_layout_payload(node_id)['items'][str(image_id)]['x'] == 875
    w._board_writer.flush()
    assert json.loads(w.store.get_creative_node_board_layout(node_id))['items'][str(image_id)]['x'] == 875
