import json
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtWidgets import QInputDialog, QPushButton

from eidory.core.filter_engine import rank_phrase_results
from eidory.core.llm_provider import LMStudioProvider
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.core.search_targets import MAX_SEARCH_PHRASES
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
        panel.edit(primary=True)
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
        assert suggest.call_args.kwargs['existing'] == ['旧工作室全景', '工作室里的磨损木桌']
        assert '工作室里的旧铁皮柜' in suggest.call_args.kwargs['removed']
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
    assert w.creative_workspace.search_source == 'phrases'
    assert [f.value for f in w.filter_workflow.plan().positive_filters] == ['旧工作室全景']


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


def test_ai_review_rejects_new_wording_for_the_same_subject():
    provider = LMStudioProvider(model_name='fixture')
    proposed = {'phrases': ['破旧工作室全景', '积尘的破办公椅', '断裂的椅背', '顶棚的悬吊轨道', '横梁上的滑轨']}
    review = {'checks': [
        {'index': 1, 'focus': '办公椅', 'keep': False},
        {'index': 2, 'focus': '椅背', 'keep': True},
        {'index': 3, 'focus': '轨道', 'keep': True},
        {'index': 4, 'focus': '轨道', 'keep': True},
    ]}
    existing = ['破旧工作室全景', '掉漆椅背的旧椅子']
    with patch.object(provider, '_chat_completion', side_effect=[
        json.dumps(proposed), json.dumps(review), '{"phrases":[]}',
    ]) as chat:
        assert provider.suggest_node_search_phrases(
            node_title='地点', note='破旧工作室，磨损的桌椅', imagination_level=87,
            existing=existing, removed=['铁皮柜'],
        ) == ['顶棚的悬吊轨道']
    requests = [json.loads(call.kwargs['messages'][1]['content']) for call in chat.call_args_list]
    assert all(req['existing'] == existing and req['removed'] == ['铁皮柜'] for req in requests[:2])
    assert requests[2]['existing'] == [*existing, '顶棚的悬吊轨道']
    assert '积尘的破办公椅' in requests[2]['already_proposed']


def test_full_keyword_list_can_generate_and_replace_without_overwriting(window):
    w = window
    _, node, _ = make_project(w)
    flow = w.creative_flow
    flow.show_planning()
    panel = flow.search_phrases
    originals = [f'手动保留的关键词 {i}' for i in range(MAX_SEARCH_PHRASES)]
    panel.save(node, originals, set())
    overview = panel.state(node).primary
    candidate = '天窗透过的强烈光束'
    next_candidate = '被水淹没的检修坑'
    provider = SimpleNamespace()
    with patch.object(w, '_make_llm_provider', return_value=provider), patch.object(
        provider, 'suggest_node_search_phrases', create=True, side_effect=[[candidate], [next_candidate]]
    ) as suggest:
        assert panel.suggest.isEnabled()
        panel.suggest.click()
        assert panel.values(node.id)[0] == [overview, *originals]
        assert panel.alternates == [candidate]
        panel.suggest.click()
        assert suggest.call_args.kwargs['existing'] == [overview, *originals, candidate]
    assert panel.alternates == [next_candidate]
    with patch.object(QInputDialog, 'getItem', return_value=('', False)):
        panel.use_alternate(next_candidate)
    assert panel.values(node.id)[0] == [overview, *originals]
    with patch.object(QInputDialog, 'getItem', return_value=(originals[-1], True)):
        panel.use_alternate(next_candidate)
    assert panel.values(node.id)[0] == [overview, *originals[:-1], next_candidate]
    assert panel.alternates == []


def test_regeneration_preserves_the_required_overview_and_manual_phrases(window):
    w = window
    _, node, _ = make_project(w)
    flow = w.creative_flow
    flow.show_planning()
    panel = flow.search_phrases
    w.creative_node_note_input.setPlainText('一间破旧的实验室，废弃后被改为维修站。')
    assert panel.values(node.id)[0] == ['破旧的实验室']
    first_chip = panel.chips.layout().itemAt(0).widget()
    assert isinstance(first_chip, QPushButton)
    assert first_chip.accessibleName() == '总体关键词：破旧的实验室'
    with patch.object(QInputDialog, 'getText', return_value=('靠墙的蓄电池', True)):
        panel.add.click()
    provider = SimpleNamespace()
    with patch.object(w, '_make_llm_provider', return_value=provider), patch.object(
        provider, 'suggest_node_search_phrases', create=True, side_effect=[
            ['吊顶上的旧管道', '地面的检修槽'], ['门边的警示灯'],
            ['照亮工作台的冷光', '地面的检修槽', '观察窗的碎玻璃']]
    ) as suggest:
        panel.suggest.click()
        panel.remove('地面的检修槽')
        panel.regenerate.click()
        assert panel.values(node.id)[0] == ['破旧的实验室', '靠墙的蓄电池', '吊顶上的旧管道']
        assert panel.alternates == ['门边的警示灯']
        panel.regenerate.click()
        assert '地面的检修槽' in suggest.call_args.kwargs['removed']
    assert panel.values(node.id)[0] == ['破旧的实验室', '靠墙的蓄电池', '照亮工作台的冷光', '观察窗的碎玻璃']
    assert w.store.get_creative_node(node.id).note == '一间破旧的实验室，废弃后被改为维修站。'
