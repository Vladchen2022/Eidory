from types import SimpleNamespace
from unittest.mock import patch

from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter
from test_filter_workflow import app, library, window


def test_exact_filename_opens_an_unindexed_picture_without_changing_the_wall(window):
    w = window
    by_name = {image.file_name: image for image in w.search_service.images}
    expected = by_name['blue-boat.png']
    unavailable = SimpleNamespace(images=[], searchable_count=0, candidate_limit=0)
    with patch.object(w.search_service, 'semantic_search', return_value=unavailable):
        rule = SearchFilter('semantic', 'BLUE-BOAT', 50)
        w.filter_workflow.apply(FilterPlan(include=(FilterGroup((rule,)),)))
        w._poll_events()
        assert not w.grid_view.images()
        assert '4 张无法判断语义' in w.filter_panel.result_label.text()
        button = w.filter_workflow.filename_button
        assert button.isVisible() and '1 张' in button.text()
        button.click()
        preview, = w._preview_dialogs
        assert preview.current_image().id == expected.id
        preview.close()
        assert not w._preview_dialogs
        assert not w.grid_view.images()

        w.filter_workflow.scope = {'kind': 'snapshot', 'image_ids': [by_name['red-car.png'].id]}
        w.filter_workflow.apply(w.filter_workflow.plan())
        w._poll_events()
        assert button.isHidden()


def test_exclude_semantics_keeps_unknowns_visible_and_reports_coverage(window):
    w = window
    unavailable = SimpleNamespace(images=[], searchable_count=0, candidate_limit=0)
    with patch.object(w.search_service, 'semantic_search', return_value=unavailable):
        rule = SearchFilter('semantic', 'red-plane', 50)
        w.filter_workflow.apply(FilterPlan(exclude=(FilterGroup((rule,)),)))
        w._poll_events()
    assert len(w.grid_view.images()) == 4
    assert '排除 0 张' in w.filter_panel.result_label.text()
    assert '4 张无法判断语义' in w.filter_panel.result_label.text()
    assert '仍可能出现在排除后的结果中' in w.filter_panel.result_label.toolTip()
    assert w.filter_workflow.filename_button.isHidden()
