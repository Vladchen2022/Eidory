from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtWidgets import QInputDialog

from eidory.core.filter_engine import rank_phrase_results
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from test_creative_flow import make_project
from test_filter_workflow import app, library, window


def test_visible_phrases_override_the_body_and_reopen_with_the_same_query(window):
    w = window
    project_id, node, _ = make_project(w)
    flow = w.creative_flow
    flow.show_planning()
    panel = flow.search_phrases
    w.creative_node_imagination_slider.setValue(82)
    with patch.object(QInputDialog, 'getText', return_value=('旧工作室全景', True)):
        panel.add.click()
    provider = SimpleNamespace(suggest_node_search_phrases=lambda **kwargs: [
        '旧工作室全景', '工作室里的旧铁皮柜', '工作室里的旧木桌'])
    with patch.object(w, '_make_llm_provider', return_value=provider), patch.object(
            provider, 'suggest_node_search_phrases', wraps=provider.suggest_node_search_phrases) as suggest:
        panel.suggest.click()
        panel.remove('工作室里的旧铁皮柜')
        with patch.object(QInputDialog, 'getText', return_value=('工作室里的磨损木桌', True)):
            panel.edit('工作室里的旧木桌')
        panel.suggest.click()
        assert suggest.call_args.kwargs['imagination_level'] == 82
        assert suggest.call_args.kwargs['note'] == node.note
    expected = ['旧工作室全景', '工作室里的磨损木桌']
    assert panel.values(node.id)[0] == expected
    assert w.store.get_creative_node(node.id).note == node.note
    assert flow.document_search.text() == '用这 2 个关键词找参考'

    # A legacy advanced-target edit must not overwrite the visible phrases.
    flow.save_targets(flow.targets())
    assert panel.values(node.id)[0] == expected
    flow.document_search.click()
    w._poll_events()
    assert [f.value for f in w.filter_workflow.plan().positive_filters] == expected
    assert w.creative_workspace.search_source == 'phrases'
    assert flow.search_brief.toolTip() == '、'.join(expected)

    w.workspace_chrome.open_library()
    w.creative_workspace.search_states.clear()
    w.creative_workspace.open_project(project_id)
    w._poll_events()
    assert w.creative_workspace.search_source == 'phrases'
    assert [f.value for f in w.filter_workflow.plan().positive_filters] == expected
    flow.show_planning()
    for phrase in expected:
        panel.remove(phrase)
    flow.document_search.click()
    w._poll_events()
    assert w.creative_workspace.search_source == 'document'
    assert [f.value for f in w.filter_workflow.plan().positive_filters] == [node.note]


def test_phrase_search_prioritizes_the_scene_and_keeps_filtered_results():
    scene = SearchFilter('semantic', '旧工作室全景', 50)
    desk = SearchFilter('semantic', '旧木桌', 50)
    cabinet = SearchFilter('semantic', '铁皮柜', 50)
    wall = [SimpleNamespace(id=i, score=score) for i, score in enumerate(
        (0.9, 0.8, 0.9, 0.85, 0.7, 0.1), 1)]
    hidden = SimpleNamespace(id=7, score=0.95)
    result = SimpleNamespace(
        evaluated_plan=FilterPlan((FilterGroup((scene, desk, cabinet), 'any'),)),
        filter_matches={scene: [hidden, wall[0], wall[1], wall[5]],
                        desk: [wall[2], wall[5]], cabinet: [wall[3], wall[4], wall[5]]},
        ranked_scope_images=wall,
    )
    ranked = rank_phrase_results(wall[:-1], result, [scene.value, desk.value, cabinet.value])
    assert ranked[0].id == 1
    assert {im.id for im in ranked[:4]} == {1, 2, 3, 4}
    assert {im.id for im in ranked} == {1, 2, 3, 4, 5}
