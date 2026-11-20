from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx2
import numpy as np
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from eidory.core.ai_vision import AIVisionAnalysis
from eidory.core.conversation_search import ConversationSearchError, LibraryScope, SearchCommand, parse_command, run_command
from eidory.core.library_filters import LibraryFilterResolver
from eidory.core.library_mcp import LibraryMCPServer
from eidory.core.llm_provider import LLMProviderError
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from eidory.core.search_service import SearchService
from eidory.core.vector_index import VectorIndex
from test_filter_workflow import app, library, window
from test_library_mcp import wait_for


class Encoder:
    model_name = 'conversation-test'
    model_revision = 'one'
    dim = 2

    def encode_text(self, text):
        return np.array({'战斗': [1, 0], '战斗场面': [.8, .6], '夜战': [0, 1], '红色': [1, 0]}[text], dtype=np.float32)


def run_immediately(target, **_kwargs):
    target()
    return True


@pytest.fixture
def indexed(library):
    _, store, images = library
    ids = {image.file_name.removesuffix('.png'): image.id for image in images}
    folder = store.ensure_collection_path(['战斗场景'])
    other = store.ensure_collection_path(['其他', '战斗场景'])
    store.assign_images_to_collection([ids['red-plane'], ids['blue-plane']], folder)
    store.assign_images_to_collection([ids['red-car'], ids['blue-boat']], other)
    for name, vector in [('red-plane', [1, 0]), ('blue-plane', [.6, .8]), ('red-car', [.96, .28]), ('blue-boat', [0, 1])]:
        store.upsert_embedding_success(image_id=ids[name], model_name=Encoder.model_name,
                                      model_revision=Encoder.model_revision, vector=np.array(vector, dtype=np.float32))
    search = SearchService(store=store, embedding_provider=Encoder(), vector_index=VectorIndex(
        store, model_name=Encoder.model_name, model_revision=Encoder.model_revision, embedding_dim=Encoder.dim,
    ))
    return store, search, folder, ids


def test_search_scope_is_resolved_or_rejected_and_refinement_cannot_widen(indexed):
    store, search, _, ids = indexed
    whole = LibraryScope('全部图库')

    def run(command, *, previous=None, selected=()):
        return run_command(store, search, command, current_scope=whole, all_scope=whole,
                           previous=previous, selected=selected)

    command = SearchCommand('search', 'folder', folder='战斗场景', include='战斗', limit=8)
    with pytest.raises(ConversationSearchError, match='同名'):
        run(command)
    with pytest.raises(ConversationSearchError, match='找不到'):
        run(SearchCommand('search', 'folder', '不存在', include='战斗'))
    batch = run(SearchCommand('search', 'folder', '其他 / 战斗场景', include='战斗', limit=8))
    assert [image.id for image in batch.images] == [ids['red-car']]
    batch = run(SearchCommand('search', 'folder', '其他 / 战斗场景', include='战斗场面', limit=8))
    assert [image.id for image in batch.images] == [ids['red-car'], ids['blue-boat']]
    refined = run(SearchCommand('refine', 'all', include='夜战'), previous=batch)
    assert [image.id for image in refined.images] == [ids['blue-boat']]
    assert refined.scope == batch.scope
    assert refined.base_count == 2

    with pytest.raises(ConversationSearchError, match='选中一张'):
        run(SearchCommand('similar'), selected=(ids['red-plane'], ids['red-car']))
    assert [image.id for image in run(SearchCommand('similar', limit=1), selected=(ids['red-plane'],)).images] == [ids['red-car']]


def test_invalid_or_overbroad_model_actions_are_rejected():
    assert parse_command({'action': 'refine', 'orientation': 'any', 'limit': 0}) == SearchCommand('refine')
    for data in ({'action': 'delete'}, {'action': 'search', 'scope': 'web'}, {'action': 'search', 'limit': 100},
                 {'action': 'search', 'limit': True}):
        with pytest.raises(ValueError):
            parse_command(data)


def test_chat_wall_refinement_undo_and_return_preserve_library_view(window, indexed):
    _, search, _, ids = indexed
    window.search_service = search
    plan = FilterPlan(include=(FilterGroup((SearchFilter('filename', 'boat'),)),))
    window.filter_workflow.apply(plan)
    window._poll_events()
    gallery = window.grid_view
    gallery.select_image_id(ids['blue-boat'])
    window.statusBar().showMessage('原图库状态')
    panel = window.conversation_search
    window.right_tab_widget.setCurrentWidget(panel)
    assert panel.isVisible()
    recorded = []

    class Planner:
        def conversation_search_command(self, prompt, context):
            recorded.append((prompt, context))
            return {'找图': SearchCommand('search', 'all', include='战斗', limit=3),
                    '只留夜战': SearchCommand('refine', 'all', include='夜战'),
                    '找这张相似的': SearchCommand('similar', limit=1)}[prompt]

    def send(prompt):
        panel.input.setPlainText(prompt)
        QTest.keyClick(panel.input, Qt.Key.Key_Return)
        QTest.qWait(20)

    with (patch.object(window, '_make_llm_provider', side_effect=lambda service: Planner()) as provider,
          patch.object(window, '_start_background_task', side_effect=run_immediately)):
        send('找图')
        page = window.library_mcp.results_page
        assert window.center_result_stack.currentWidget() is page
        assert page.from_conversation and panel.isVisible()
        assert window.statusBar().currentMessage() == '对话找图结果 · 3 张'
        initial_ids = [image.id for image in page.grid.images()]
        assert initial_ids == [ids['red-plane'], ids['red-car'], ids['blue-plane']]
        send('只留夜战')
        assert [image.id for image in page.grid.images()] == [ids['blue-plane']]
        assert '上一批 3 张' in panel.history.toPlainText()
        assert recorded[-1][1]['previous_result']['result_count'] == 3
        panel.undo_button.click()
        assert [image.id for image in page.grid.images()] == initial_ids
        page.grid.select_image_id(ids['red-plane'])
        send('找这张相似的')
        assert recorded[-1][1]['selected_count'] == 1
        assert all(image.id != ids['red-plane'] for image in page.grid.images())
        assert '参考图片' in panel.history.toPlainText()
        assert all(call.args == ('lm_studio',) for call in provider.call_args_list)

    page.return_button.click()
    assert window.center_result_stack.currentWidget() is gallery
    assert window.filter_workflow.plan() == plan
    assert gallery.selected_image_ids() == [ids['blue-boat']]
    assert window.statusBar().currentMessage() == '原图库状态'


def test_model_failure_can_search_original_text_and_late_results_do_not_replace_another_view(window, indexed):
    _, search, _, ids = indexed
    window.search_service = search
    panel = window.conversation_search
    window.right_tab_widget.setCurrentWidget(panel)

    class Unavailable:
        def conversation_search_command(self, *_args):
            raise LLMProviderError('offline')

    with (patch.object(window, '_make_llm_provider', return_value=Unavailable()),
          patch.object(window, '_start_background_task', side_effect=run_immediately)):
        panel.input.setPlainText('红色')
        panel.submit()
        QTest.qWait(20)
        assert panel.fallback_button.isVisible()
        assert panel.current is None
        work = []
        with patch.object(window, '_start_background_task', side_effect=lambda target, **_: work.append(target) or True):
            panel.fallback_button.click()
            window.right_tab_widget.setCurrentIndex(0)
            work.pop()()
            QTest.qWait(20)

    assert panel.current.images[0].id == ids['red-plane']
    assert window.center_result_stack.currentWidget() is window.grid_view
    window.right_tab_widget.setCurrentWidget(panel)
    panel.results_button.click()
    assert window._in_conversation_results()
    window.right_tab_widget.setCurrentIndex(0)
    assert window.center_result_stack.currentWidget() is window.grid_view


def test_seven_manual_conditions_match_conversation_and_mcp(window, indexed):
    store, search, folder, ids = indexed
    window.search_service = search
    target = ids['blue-plane']
    store.add_tags_to_images([target, ids['red-plane'], ids['blue-boat']], ['逆光'])
    tag_id = next(tag.id for tag in store.list_tags() if tag.tag_name == '逆光')
    analysis = AIVisionAnalysis('outdoor', 'natural', 'night', 'rain', 'long', 'eye_level',
                                ['back_light'], {}, '', {}, character_age_group='young_adult')
    for image_id in (target, ids['red-plane'], ids['blue-boat']):
        for analysis_type in ('scene', 'character'):
            store.upsert_ai_vision_success(image_id=image_id, provider_name='fixture', model_name='fixture',
                                          prompt_version='one', analysis_type=analysis_type, analysis=analysis,
                                          source_modified_time_ns=store.get_image(image_id).modified_time_ns)

    manual = FilterPlan(include=(FilterGroup((
        SearchFilter('semantic', '战斗', 50), SearchFilter('color', (0, 0, 255), 50),
        SearchFilter('collection', str(folder)), SearchFilter('tag', f'all:{tag_id}'),
        SearchFilter('orientation', 'landscape'), SearchFilter('ai_vision', 'time_of_day:night'),
        SearchFilter('ai_vision', 'character_age_group:young_adult'),
    )),))
    window.filter_workflow.apply(manual)
    window._poll_events()
    manual_ids = [image.id for image in window.grid_view.images()]
    assert manual_ids == [target]

    filters = {'keep': [{'match_mode': 'all', 'conditions': [
        {'kind': 'semantic', 'value': '战斗'}, {'kind': 'color', 'value': '#0000FF'},
        {'kind': 'folder', 'value': '/战斗场景'}, {'kind': 'tag', 'value': '逆光'},
        {'kind': 'orientation', 'value': '横图'}, {'kind': 'ai_scene', 'value': '夜晚'},
        {'kind': 'ai_character', 'field': '年龄段', 'value': '青年'},
    ]}]}
    command = parse_command({'action': 'search', 'scope': 'all', 'limit': 8, 'filters': filters})
    panel = window.conversation_search
    window.right_tab_widget.setCurrentWidget(panel)

    class Planner:
        def conversation_search_command(self, *_args):
            return command

    with (patch.object(window, '_make_llm_provider', return_value=Planner()),
          patch.object(window, '_start_background_task', side_effect=run_immediately)):
        panel.input.setPlainText('用七项条件找图')
        panel.submit()
        QTest.qWait(20)

    page = window.library_mcp.results_page
    assert [image.id for image in page.grid.images()] == manual_ids
    summary = panel.history.toPlainText()
    for text in ('#0000FF', '强度 50', '文件夹 › 战斗场景', '用户标签 › 逆光', '方向 › 横图', '夜晚', '青年'):
        assert text in summary

    shown = []
    server = LibraryMCPServer(store, search, lambda: True, port=0, show_images=lambda _: None,
                              show_filtered_images=lambda images, batch: shown.append((images, batch)))
    server.start('fixture')

    async def verify_mcp():
        async with (httpx2.AsyncClient(headers={'Authorization': 'Bearer fixture'}, trust_env=False) as http,
                    Client(streamable_http_client(server.endpoint, http_client=http), mode='legacy') as client):
            reply = await client.call_tool('search_images', {'filters': filters, 'limit': 8})
            assert not reply.is_error, reply.content
            found = reply.structured_content
            assert [entry['image_id'] for entry in found['images']] == manual_ids
            assert found['applied_filters'] == panel.current.applied_filters
            assert found['matching_count'] == 1
            opened = await client.call_tool('show_results', {'result_id': found['result_id']})
            assert opened.structured_content == {'shown_count': 1}
            only_tags = {'keep': [{'match_mode': 'any', 'conditions': [{'kind': 'tag', 'value': '逆光'}]}]}
            tag_batch = await client.call_tool('search_images', {'filters': only_tags})
            assert {item['image_id'] for item in tag_batch.structured_content['images']} == {target, ids['red-plane'], ids['blue-boat']}
            narrowed = await client.call_tool('refine_results', {'result_id': found['result_id'],
                'filters': {'exclude': [{'match_mode': 'any', 'conditions': [{'kind': 'ai_scene', 'value': 'night'}]}]}})
            assert not narrowed.is_error, narrowed.content
            assert narrowed.structured_content['images'] == []
            assert narrowed.structured_content['base_count'] == 1
            invalid = await client.call_tool('search_images', {'filters': {'keep': [{'match_mode': 'all',
                'conditions': [{'kind': 'tag', 'value': '不存在的标签'}]}]}})
            assert invalid.is_error

    try:
        wait_for(lambda: server.ready)
        asyncio.run(verify_mcp())
    finally:
        server.stop()
        wait_for(lambda: not server.running)
    window.library_mcp._show_filtered_results(*shown[0])
    assert window.right_tab_widget.currentWidget() is panel
    assert 'MCP' in panel.history.toPlainText()
    assert [image.id for image in page.grid.images()] == manual_ids


def test_ai_label_without_field_resolves_unambiguous_values_and_rejects_ambiguous_ones(indexed):
    store, *_ = indexed
    resolver = LibraryFilterResolver(store, [])
    assert resolver._vision_value('ai_character', None, '青年') == ('character_age_group', 'young_adult')
    assert resolver._vision_value('ai_scene', None, 'night') == ('time_of_day', 'night')
    with pytest.raises(ConversationSearchError, match='多个'):
        resolver._vision_value('ai_scene', None, 'unknown')
    with pytest.raises(ConversationSearchError, match='不在筛选列表'):
        resolver._vision_value('ai_character', 'character_age_group', '士兵')
