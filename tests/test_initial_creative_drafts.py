from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eidory.core.creative_templates import creative_template_by_id
from eidory.core.llm_provider import CreativeNodeNoteSuggestion
from test_filter_workflow import app, library, window


@pytest.mark.parametrize('has_input', [False, True])
def test_ai_theme_opens_project_without_starting_batch(window, has_input):
    w, flow = window, window.creative_flow
    flow.show_planning()
    flow.start_template.setCurrentIndex(flow.start_template.findData('sceneInterior'))
    brief = '港口旧仓库' if has_input else ''
    extra = '确定只有两名工匠' if has_input else ''
    flow.start_brief.setPlainText(brief)
    flow.start_extra.setPlainText(extra)
    seed_calls = []
    batch_calls = []

    def seed(**kwargs):
        seed_calls.append(kwargs)
        return SimpleNamespace(title='雨夜仓库', brief='雨夜的工匠在仓库修理旧机械。', extra='昏暗的天光'), 'fixture'

    def complete(**kwargs):
        batch_calls.append(kwargs)
        return CreativeNodeNoteSuggestion(note='潮湿的木板上留有深浅不一的车轮痕迹。', search_query='雨夜仓库木板'), 'fixture'

    provider = SimpleNamespace(generate_creative_project_seed=seed, generate_creative_node_note=complete)
    with patch.object(w, '_make_llm_provider', return_value=provider):
        assert flow.suggest_button.isVisible() and flow.suggest_button.isEnabled()
        flow.suggest_button.click()
        assert not flow.suggest_button.isEnabled()
        assert w.task_control.current is not None
        w._poll_events()
        project_id = w.current_creative_project_id
        assert w.center_result_stack.currentWidget() is flow.home
        assert flow.home_stack.currentWidget() is flow.overview
        assert w.generate_all_creative_nodes_button.isVisible() and w.generate_all_creative_nodes_button.isEnabled()
        assert w.task_control.current is None and not batch_calls
        assert len(seed_calls) == 1
        assert seed_calls[0]['brief_hint'] == brief and seed_calls[0]['extra_hint'] == extra
        assert seed_calls[0]['template_label'] == creative_template_by_id('sceneInterior').label
        assert w.creative_template_combo.currentData() == 'sceneInterior'
        project = w.store.get_creative_project(project_id)
        if has_input:
            assert project.brief.startswith(brief + '\n\n')
            assert w.creative_workspace.store.project(project_id)['extra'] == extra
        w.generate_all_creative_nodes_button.click()
        w._poll_events()
    assert batch_calls and len(seed_calls) == 1
    assert w.task_control.current is None and w.generate_all_creative_nodes_button.isEnabled()


def test_cancel_ai_theme_ignores_queued_result_and_releases_start_button(window):
    w, flow = window, window.creative_flow
    flow.show_planning()
    provider = SimpleNamespace(generate_creative_project_seed=lambda **_: (
        SimpleNamespace(title='雨夜仓库', brief='雨夜的工匠在仓库修理旧机械。'), 'fixture'))
    with patch.object(w, '_make_llm_provider', return_value=provider):
        flow.suggest_button.click()
        assert w.task_control.current is not None
        w.task_control.button.click()
        w._poll_events()
    assert not w.store.list_creative_projects()
    assert flow.suggest_button.isEnabled() and w.task_control.current is None


@pytest.mark.parametrize('edit_during_generation', [False, True])
def test_project_start_installs_editable_notes_and_search_terms_for_the_chosen_template(window, edit_during_generation):
    w, flow = window, window.creative_flow
    template = creative_template_by_id('story')
    flow.show_planning()
    assert flow.draft_button.isVisible() and not flow.draft_button.isEnabled()
    flow.start_brief.setPlainText('把一间破旧的实验室改成维修站')
    flow.start_extra.setPlainText('只保留两位维修工')
    flow.start_template.setCurrentIndex(flow.start_template.findData(template.id))
    seen = []
    edited = []

    def generate(*, project_brief, project_extra, nodes, previous, language):
        assert project_brief == '把一间破旧的实验室改成维修站'
        assert project_extra == '只保留两位维修工'
        assert len(nodes) <= 4
        assert bool(previous) == bool(seen)
        seen.extend(nodes)
        if edit_during_generation and not edited:
            edited.extend(node['id'] for node in nodes[:2])
            w.store.update_creative_node(edited[0], note='先写下的构思，保留。')
            w.workflow_upgrade.state.update_search_targets(edited[1], phrases={'primary': '手填总体词'})
        return {node['id']: {'note': f"旧实验室里的{node['title']}设定",
                             'overview': f"维修站的{node['title']}全景",
                             'phrases': ['维修站的落地灯', '维修站地面走线']}
                for node in nodes}

    with patch.object(w, '_make_llm_provider', return_value=SimpleNamespace(generate_initial_creative_drafts=generate)):
        flow.draft_button.click()
        w._poll_events()

    project_id = w.current_creative_project_id
    assert not w._creative_all_nodes_in_progress and not w.task_control.current
    assert w.center_result_stack.currentWidget() is flow.home
    nodes = w.store.list_creative_nodes(project_id)
    root = next(node for node in nodes if node.parent_id is None)
    children = [node for node in nodes if node.parent_id is not None]
    assert root.note == '把一间破旧的实验室改成维修站'
    assert {row['id'] for row in seen} == {node.id for node in children}
    assert {node.title for node in children if node.parent_id == root.id} == {node.title for node in template.root.children}
    if edited:
        assert w.store.get_creative_node(edited[0]).note == '先写下的构思，保留。'
        assert flow.search_phrases.values(edited[1])[0] == ['手填总体词']
    for node in children:
        if node.id not in edited:
            assert node.note == f'旧实验室里的{node.title}设定'
            overview = node.note if node.title == '地点' else f'维修站的{node.title}全景'
            assert flow.search_phrases.values(node.id)[0] == [overview, '维修站的落地灯', '维修站地面走线']
    target = next(node for node in children if node.id not in edited)
    flow.select_node(target.id)
    flow.show_planning()
    assert w.creative_node_note_input.toPlainText() == target.note
    assert not w.creative_node_note_input.isReadOnly()
    flow.document_search.click()
    w._poll_events()
    expected = target.note if target.title == '地点' else f'维修站的{target.title}全景'
    assert w.filter_workflow.plan().positive_filters[0].value == expected
