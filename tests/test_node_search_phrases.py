import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from PySide6.QtWidgets import QInputDialog, QPushButton

from eidory.core.filter_engine import FilterEngine, rethreshold_result, result_filter_matches
from eidory.core.llm_provider import LMStudioProvider
from eidory.core.scanner import ImageScanner
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.core.search_targets import MAX_SEARCH_PHRASES, node_phrase_state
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
    assert w.current_chain_result.reference_queries == tuple(expected)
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


def test_phrase_search_requires_relevance_to_the_scene_and_never_pads_weak_matches(library):
    scene = SearchFilter('semantic', '旧工作室全景', 50)
    desk = SearchFilter('semantic', '旧木桌', 50)
    plan = FilterPlan((FilterGroup((scene, desk), 'any'),))
    wall = [replace(library[2][0], id=i) for i in range(1, 501)]
    scores = {scene.value: {1: .46, 2: .42, 3: .41, 4: .39, 5: .26}, desk.value: {5: .37, 6: .40}}

    def semantic_search(query, **_):
        images = sorted([replace(im, score=scores[query].get(im.id, .11 + im.id / 10000)) for im in wall],
                        key=lambda im: -im.score)
        return SimpleNamespace(images=images, searchable_count=len(images), candidate_limit=len(images))

    engine = FilterEngine(library[1], SimpleNamespace(semantic_search=semantic_search))
    assert 6 in {im.id for im in engine.evaluate(plan, wall).images}
    node_plan = FilterPlan(reference=(scene, desk))
    result = engine.evaluate(node_plan, wall)
    assert [im.id for im in result.images] == [1, 2, 3, 4, 5]
    assert [im.id for im in result_filter_matches(result, desk)] == [5]
    assert result.images[-1].score == .37

    strict = replace(node_plan, reference=(replace(scene, score_threshold=100), desk))
    assert [im.id for im in rethreshold_result(result, strict).images] == [1, 5]
    scores = {scene.value: {1: .19}, desk.value: {2: .21}}
    assert not engine.evaluate(node_plan, wall).images


def test_location_keywords_exclude_camera_directions_even_at_high_imagination():
    provider = LMStudioProvider(model_name='fixture')
    output = json.dumps({'phrases': ['广角畸变的实验室入口', '实验室的地下一层入口', '玻璃隔断的实验室观察走廊', '独立排风的试验分区']})
    review = json.dumps({'checks': [{'index': i, 'focus': focus, 'keep': True} for i, focus in enumerate(
        ['地下入口', '观察走廊', '试验分区'], 1)]})
    with patch.object(provider, '_chat_completion', side_effect=[output, review]) as chat:
        phrases = provider.suggest_node_search_phrases(node_title='维修站', node_path='项目 / 地点 / 维修站',
            note='一间破旧实验室', imagination_level=93, existing=['破旧实验室全景'])
    assert phrases == ['实验室的地下一层入口', '玻璃隔断的实验室观察走廊', '独立排风的试验分区']
    assert '地点' == json.loads(chat.call_args_list[0].kwargs['messages'][1]['content'])['node_role']

    stored = {'search_targets_json': json.dumps({'phrases': {'primary': '破旧实验室全景',
                   'values': ['广角畸变的实验室入口', *phrases]}})}
    location = node_phrase_state(stored, '', role='地点')
    assert location.queries == ['破旧实验室全景', *phrases]
    assert '广角畸变的实验室入口' in location.details
    assert '广角畸变的实验室入口' in node_phrase_state(stored, '', role='构图').queries

    note = '客厅一角被改造为工作区，保留了沙发和茶几。这是家，并非专业实验室。'
    assert node_phrase_state(stored, note, role='地点', base_query='破旧实验室全景').primary == '客厅一角被改造为工作区'
    payload = json.loads(stored['search_targets_json'])
    payload['phrases']['primary_origin'] = 'manual'
    stored['search_targets_json'] = json.dumps(payload)
    assert node_phrase_state(stored, note, role='地点', base_query='破旧实验室全景').primary == '破旧实验室全景'


def test_photo_details_only_show_terms_that_admitted_that_photo(window, library):
    w = window
    _, node, _ = make_project(w)
    flow = w.creative_flow
    flow.show_planning()
    flow.search_phrases.save(node, ['观察走廊'], set(), primary='室内工作区')
    pictures = library[2]

    def semantic(query, **_):
        scores = [.47, .16, .12, .11] if query == '室内工作区' else [.17, .52, .14, .10]
        images = sorted([replace(im, score=score) for im, score in zip(pictures, scores)], key=lambda im: -im.score)
        return SimpleNamespace(images=images, searchable_count=len(images), candidate_limit=len(images))

    with patch.object(w.search_service, 'semantic_search', side_effect=semantic):
        flow.document_search.click()
        w._poll_events()
    images = w.grid_view.images()
    assert [image.id for image in images] == [pictures[0].id]
    assert w._match_reason_text(images[0]) == '首轮关键词：室内工作区（0.4700）'
    assert w.grid_view._badges_by_image_id[images[0].id] == ['关键词：室内工作区']


def test_reference_wall_filters_narrow_only_node_candidates_and_restore_after_clear(window, library):
    w = window
    project_id, node, _ = make_project(w)
    flow, panel = w.creative_flow, w.filter_panel
    extras = Path(library[2][0].file_path).parent.parent / 'outside-candidates'
    extras.mkdir()
    for i in range(16):
        Image.new('RGB', (16, 16), 'gray').save(extras / f'unrelated-{i}.png')
    ImageScanner(w.store, w.thumbnailer).scan_folder(str(extras))
    wall = w.store.list_images(limit=None)
    names = ('red-plane.png', 'red-car.png', 'blue-plane.png', 'blue-boat.png')
    scenes = dict(zip(names, [.50, .49, .48, .47]))
    worn = dict(zip(names, [.72, .60, .24, .10]))
    ancient = dict(zip(names, [.15, .48, .12, .20]))
    primary = flow.search_phrases.state(node).primary
    candidate_ids = {im.id for im in wall if im.file_name in names}
    primary_default = .10
    requests = []

    def semantic(query, **kwargs):
        requests.append((query, set(kwargs['allowed_image_ids'])))
        scores, default = {primary: (scenes, primary_default), '破旧': (worn, .92), '古代': (ancient, .92)}[query]
        images = sorted([replace(im, score=scores.get(im.file_name, default)) for im in wall
                         if im.id in kwargs['allowed_image_ids']], key=lambda im: -im.score)
        return SimpleNamespace(images=images, searchable_count=len(images), candidate_limit=len(images))

    def visible():
        return {im.file_name for im in w.grid_view.images()}

    with patch.object(w.search_service, 'semantic_search', side_effect=semantic):
        flow.show_planning()
        flow.document_search.click()
        w._poll_events()
        assert visible() == set(names)
        assert requests == [(primary, {im.id for im in wall})]
        # The index may now rank every previously unrelated image first.
        primary_default = .99
        include = panel.quick_fields['include']
        exclude = panel.quick_fields['exclude']
        assert include.isVisible() and exclude.isVisible()
        include.setText('破旧')
        include.returnPressed.emit()
        w._poll_events()
        assert visible() == {'red-plane.png', 'red-car.png'}
        exclude.setText('古代')
        exclude.returnPressed.emit()
        w._poll_events()
        assert visible() == {'red-plane.png'}
        photo = w.grid_view.images()[0]
        assert w.grid_view._badges_by_image_id[photo.id] == [f'关键词：{primary[:20]}']
        assert w._match_reason_text(photo).splitlines() == [f'首轮关键词：{primary}（0.5000）', '保留细筛：破旧（0.7200）']

        w.workspace_chrome.open_library()
        assert not include.text() and not exclude.text()
        # Restore the frozen scope from disk, including a legacy plan shape.
        workflow = w.creative_workspace.store
        saved = json.loads(workflow.node(node.id)['search_json'])
        legacy = saved['view']['filter_plan']
        legacy['quick_include'] = legacy.pop('include')[0]['filters'][0]
        legacy['quick_exclude'] = legacy.pop('exclude')[0]['filters'][0]
        legacy['include'] = [{'match_mode': 'any', 'filters': legacy.pop('reference')}]
        workflow.save_node(node.id, search_json=json.dumps(saved))
        w.creative_workspace.search_states.clear()
        w.creative_workspace.open_project(project_id)
        w._poll_events()
        assert not include.text() and not exclude.text()
        assert visible() == {'red-plane.png'}
        assert w.filter_workflow.plan().refinement_include == (SearchFilter('semantic', '破旧', 50),)
        assert w.filter_workflow.plan().negative_filters == (SearchFilter('semantic', '古代', 50),)

        panel.remove_condition('include', 0, 0)
        include.returnPressed.emit()
        w._poll_events()
        assert visible() == set(names) - {'red-car.png'}
        panel.clear_button.click()
        w.simple_search.update()
        w._poll_events()
        assert visible() == set(names)
        baseline = w.filter_workflow.plan()
        assert baseline.reference == (SearchFilter('semantic', primary, 50),)
        assert all(box.isVisible() for box in panel.section_boxes.values())

        panel.put_condition('include', 0, SearchFilter('semantic', '破旧', 50))
        panel.put_condition('include', 0, SearchFilter('filename', 'plane'))
        panel.add_group('include')
        panel.set_group_mode('include', 1, 'any')
        panel.put_condition('include', 1, SearchFilter('filename', 'boat'))
        panel.put_condition('include', 1, SearchFilter('filename', 'unrelated'))
        panel.put_condition('exclude', 0, SearchFilter('semantic', '古代', 50))
        panel.put_condition('exclude', 0, SearchFilter('filename', 'blue'))
        panel.apply_button.click()
        w._poll_events()
        assert visible() == {'red-plane.png', 'blue-boat.png'}

        panel.set_group_mode('exclude', 0, 'any')
        w._poll_events()
        assert visible() == {'red-plane.png'}
        assert w.filter_workflow.plan().reference == baseline.reference

        panel.clear_button.click()
        w.simple_search.update()
        w._poll_events()
        assert visible() == set(names)
        assert w.filter_workflow.plan() == baseline
        w.filter_workflow.undo()
        w._poll_events()
        assert visible() == {'red-plane.png'}
        assert {query for query, _ in requests[1:]} == {'破旧', '古代'}
        assert all(ids == candidate_ids for _, ids in requests[1:])

        # Only a new first-round keyword search is allowed to widen the scope.
        flow.show_planning()
        flow.document_search.click()
        w._poll_events()
        assert requests[-1][0] == primary
        assert visible() == {im.file_name for im in wall if im.file_name.startswith('unrelated-')}


def test_empty_first_round_cannot_be_repopulated_by_a_refinement(window, library):
    w = window
    _, node, _ = make_project(w)
    flow = w.creative_flow
    primary = flow.search_phrases.state(node).primary
    weak_matches = [replace(im, score=.10) for im in library[2]]

    with patch.object(w.search_service, 'semantic_search', return_value=SimpleNamespace(
            images=weak_matches, searchable_count=len(weak_matches), candidate_limit=len(weak_matches))) as search:
        flow.show_planning()
        flow.document_search.click()
        w._poll_events()
        assert not w.grid_view.images()

        include = w.filter_panel.quick_fields['include']
        include.setText('破旧')
        include.returnPressed.emit()
        w._poll_events()
        assert not w.grid_view.images()
        search.assert_called_once()
        assert search.call_args.args == (primary,)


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
