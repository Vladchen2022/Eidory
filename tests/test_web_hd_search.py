import base64
import io
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from PIL import Image, ImageDraw
from PySide6.QtCore import QMimeData, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox

from eidory.core.image_upscale import ImageReplacement, digest
from eidory.core.browser_image_search import _serve_preview
from eidory.core.preview_annotations import AnnotationStore, Stroke
from eidory.core.scanner import ImageScanner
from eidory.core.thumbnailer import Thumbnailer
from eidory.core.web_hd_search import (
    GOOGLE_VISION, _connect_public, load_candidate, prepare_query, replace_with_candidate, search_google,
)
from eidory.ui.web_hd_search import WebHDSearchDialog, WebSearchSettings
from test_filter_workflow import app, library, window
from test_image_upscale import annotate, annotations


def test_web_hd_replacement_keeps_image_identity_and_restores_bytes(library, tmp_path):
    paths, store, images = library
    original = next(image for image in images if image.file_name == 'red-plane.png')
    candidate_path = tmp_path / 'hq.jpg'
    Image.new('RGB', (360, 240), 'red').save(candidate_path)
    query = prepare_query(original.file_path)
    candidate = load_candidate(query, tmp_path, file=candidate_path)
    replacement = ImageReplacement(store, paths)
    annotate(store, original)
    notes = AnnotationStore(store.database_path)
    ink = (Stroke(((.1, .2), (.8, .9)), .01, '#E53935'),)
    notes.save(original.id, ink, (original.file_size, original.modified_time_ns))
    before = annotations(store, original.id)

    updated = replace_with_candidate(replacement, original.id, query, candidate, tmp_path)
    assert (updated.width, updated.height) == (360, 240)
    assert updated.id == original.id and updated.file_path == original.file_path
    assert updated.is_favorite and updated.note == '不覆盖的备注'
    assert notes.load(updated.id) == (ink, (updated.file_size, updated.modified_time_ns))
    ImageScanner(store, Thumbnailer(paths.thumbnail_dir)).scan_folder(str(Path(updated.file_path).parent))
    assert annotations(store, original.id) == before
    assert replacement.latest(original.id)['kind'] == 'web_hd'
    restored = replacement.restore(original.id, kind='web_hd')
    assert digest(restored.file_path) == query.checksum
    assert notes.load(restored.id) == (ink, (restored.file_size, restored.modified_time_ns))
    assert annotations(store, original.id) == before
    assert replacement.latest(original.id) is None


def test_search_only_returns_bigger_matching_frames_without_uploading_metadata(tmp_path, monkeypatch):
    low = tmp_path / 'with-private-name.jpg'
    exif = Image.Exif()
    exif[270] = 'source photo metadata'
    high = Image.new('RGB', (300, 200), 'ivory')
    ImageDraw.Draw(high).ellipse((21, 35, 95, 125), fill='black')
    high.resize((120, 80)).save(low, exif=exif)
    files = {
        'https://example.com/original.png': high,
        'https://example.com/same-size.png': high.resize((120, 80)),
        'https://example.com/crop.png': high.crop((0, 0, 220, 200)),
        'https://example.com/mismatch.png': Image.new('RGB', (300, 200), 'ivory'),
    }

    def download(url, destination, **_):
        files[url].save(destination, 'PNG')
        return url

    monkeypatch.setattr('eidory.core.web_hd_search.download_candidate', download)
    response = Mock(status_code=200)
    response.json.return_value = {'responses': [{'webDetection': {
        'fullMatchingImages': [{'url': url} for url in files],
        'pagesWithMatchingImages': [{'url': 'https://example.com/article',
                                     'fullMatchingImages': [{'url': next(iter(files))}]}],
        'visuallySimilarImages': [{'url': 'https://example.com/visual.png'}],
    }}]}
    post = Mock(return_value=response)
    monkeypatch.setattr('eidory.core.web_hd_search.requests.post', post)

    candidates, checked = search_google(prepare_query(low), tmp_path, 'test-key', lambda: False)
    assert checked == len(files)
    assert [(item.size, item.page) for item in candidates] == [((300, 200), 'https://example.com/article')]
    request = post.call_args.kwargs
    assert request['headers'] == {'X-Goog-Api-Key': 'test-key'}
    payload = request['json']['requests'][0]['image']['content']
    with Image.open(io.BytesIO(base64.b64decode(payload))) as sent:
        assert sent.size == (120, 80) and not sent.getexif()
    assert 'with-private-name' not in str(request)


def test_configured_search_uploads_and_displays_matching_result_without_prompts(window, app, library, monkeypatch):
    _, _, images = library
    original = next(image for image in images if image.file_name == 'red-plane.png')
    keys = {}
    monkeypatch.setattr('eidory.ui.web_hd_search.has_saved_key', lambda: bool(keys))
    monkeypatch.setattr('eidory.ui.web_hd_search.set_saved_key', lambda key: keys.update(vision=key))
    monkeypatch.setattr('eidory.core.web_hd_search.vision_key', lambda: keys.get('vision', ''))
    monkeypatch.delenv('GOOGLE_CLOUD_VISION_API_KEY', raising=False)
    monkeypatch.delenv('GOOGLE_VISION_API_KEY', raising=False)
    url = 'https://example.com/full.png'
    response = Mock(status_code=200)
    response.json.return_value = {'responses': [{'webDetection': {'fullMatchingImages': [{'url': url}]}}]}
    post = Mock(return_value=response)
    monkeypatch.setattr('eidory.core.web_hd_search.requests.post', post)
    def download(link, destination, **_):
        assert link == url
        Image.new('RGB', (360, 240), 'red').save(destination, 'PNG')
        return link

    monkeypatch.setattr('eidory.core.web_hd_search.download_candidate', download)
    opened = Mock(side_effect=AssertionError('unexpected browser'))
    monkeypatch.setattr('eidory.ui.web_hd_search.QDesktopServices.openUrl', opened)
    monkeypatch.setattr(QInputDialog, 'getText', Mock(side_effect=AssertionError('unexpected input prompt')))
    monkeypatch.setattr(QMessageBox, 'question', Mock(side_effect=AssertionError('unexpected search prompt')))
    monkeypatch.setattr(window, '_start_background_task',
                        type(window)._start_background_task.__get__(window))
    clipboard = app.clipboard()
    initial_text = clipboard.text()

    dialog = WebHDSearchDialog(window, original)
    dialog.open()
    _wait(app, dialog.cloud_search_button.isEnabled)
    assert not dialog.cloud_search_button.isVisible()
    post.assert_not_called()
    dialog.reject()

    settings = window.findChild(WebSearchSettings)
    settings.key_input.setText('test-key')
    settings.save_button.click()
    assert not settings.key_input.text()
    assert '已存入 Mac 钥匙串' in settings.state.text()
    dialog = WebHDSearchDialog(window, original)
    dialog.open()
    _wait(app, dialog.cloud_search_button.isEnabled)
    assert dialog.cloud_search_button.isVisible()
    dialog.cloud_search_button.click()
    _wait(app, dialog.replace_button.isEnabled)

    opened.assert_not_called()
    assert clipboard.text() == initial_text
    assert '新增 1 张高清候选' in dialog.status.text()
    assert dialog.choices.currentData().size == (360, 240)
    assert post.call_args.args == (GOOGLE_VISION,)
    assert post.call_args.kwargs['headers'] == {'X-Goog-Api-Key': 'test-key'}
    dialog.reject()


@pytest.mark.parametrize('url', ['https://127.0.0.1/', 'http://[::1]/', 'https://user@example.com/a',
                                 'file:///tmp/a', 'https://example.com:8080/a'])
def test_candidate_download_rejects_nonpublic_and_nonstandard_targets(url):
    with pytest.raises(ValueError):
        _connect_public(url, 1)


def _wait(app, condition):
    end = time.monotonic() + 8
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(.005)
    assert condition()


def test_wall_context_keeps_comparison_open_after_launching_lens(window, app, library, tmp_path, monkeypatch):
    _, store, images = library
    original = next(image for image in images if image.file_name == 'red-plane.png')
    menu = window._build_grid_context_menu(selected_images=[original], context_image=original)
    assert [action.text() for action in menu.actions() if action.data() == 'search_web_hd'] == ['搜索高清图片（Google）…']
    multiple = window._build_grid_context_menu(selected_images=images[:2], context_image=original)
    assert not any(action.data() == 'search_web_hd' for action in multiple.actions())
    window.grid_view.set_images([original])
    app.processEvents()
    monkeypatch.setattr('eidory.ui.web_hd_search.environment_key', lambda: '')
    monkeypatch.setattr('eidory.ui.web_hd_search.has_saved_key', lambda: False)
    search = SimpleNamespace(url='https://lens.google.com/uploadbyurl?url=https%3A%2F%2Fexample.com%2Fpreview.jpg',
                             close=Mock())
    start = Mock(return_value=search)
    opened = Mock(return_value=True)
    monkeypatch.setattr('eidory.ui.web_hd_search.start_browser_image_search', start)
    monkeypatch.setattr('eidory.ui.web_hd_search.QDesktopServices.openUrl', opened)
    monkeypatch.setattr(window, '_start_background_task',
                        type(window)._start_background_task.__get__(window))
    point = window.grid_view._rects[0].center()
    def select_hd_action():
        popup = QApplication.activePopupWidget()
        if isinstance(popup, QMenu):
            action = next((action for action in popup.actions() if action.data() == 'search_web_hd'), None)
            if action:
                popup.setActiveAction(action)
            QTest.keyClick(popup, Qt.Key.Key_Return if action else Qt.Key.Key_Escape)

    QTimer.singleShot(80, select_hd_action)
    QTest.mouseClick(window.grid_view.viewport(), Qt.MouseButton.RightButton, pos=point)
    _wait(app, lambda: opened.called)
    assert opened.call_args.args[0] == QUrl(search.url)
    with Image.open(io.BytesIO(start.call_args.args[0])) as preview:
        assert preview.size == (120, 80) and not preview.getexif()
    assert window._web_hd_browser_search is search

    dialog = window.findChild(WebHDSearchDialog)
    assert dialog.isVisible() and not dialog.isModal()
    assert not dialog.cloud_search_button.isVisible()
    assert 'Exact matches' in dialog.status.text()
    assert '120 × 80' in dialog.original_label.text()
    smaller = tmp_path / 'thumbnail.png'
    Image.new('RGB', (60, 40), 'red').save(smaller)
    dialog.after.candidateDropped.emit(QUrl.fromLocalFile(str(smaller)))
    _wait(app, lambda: '候选尺寸不足' in dialog.status.text())
    assert '候选 60 × 40，原图 120 × 80' in dialog.status.text()
    assert not dialog.replace_button.isEnabled()

    candidate = tmp_path / 'original-size.png'
    Image.new('RGB', (360, 240), 'red').save(candidate)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(candidate))])
    viewport = dialog.after.viewport()
    point = viewport.rect().center()
    enter = QDragEnterEvent(point, Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(viewport, enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(point), Qt.DropAction.CopyAction, mime,
                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(viewport, drop)
    assert drop.isAccepted()
    _wait(app, dialog.replace_button.isEnabled)
    assert '360 × 240' in dialog.choices.currentText()
    assert store.get_image(original.id).width == 120
    dialog.reject()


def test_wall_drop_targets_the_hovered_thumbnail_and_keeps_import_separate(window, app, library, tmp_path, monkeypatch):
    _, store, images = library
    original = next(image for image in images if image.file_name == 'red-plane.png')
    other = next(image for image in images if image.id != original.id)
    window.grid_view.set_images([other, original])
    window.grid_view.select_image_id(other.id)
    app.processEvents()
    target = window.grid_view._rects[1].center()
    imports = []
    window.grid_view.dropPayloadDropped.disconnect(window._import_drop_payload_to_selected_collection)
    window.grid_view.dropPayloadDropped.connect(imports.append)
    candidate_path = tmp_path / 'candidate.jpg'
    Image.new('RGB', (360, 240), 'red').save(candidate_path)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(candidate_path))])
    for point, paths in ((window.grid_view.viewport().rect().bottomLeft(), [candidate_path]),
                         (target, [candidate_path, tmp_path / 'another.jpg'])):
        batch = QMimeData()
        batch.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
        event = QDropEvent(QPointF(point), Qt.DropAction.CopyAction, batch,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        window.grid_view.dropEvent(event)
        assert imports[-1]['local_paths'] == [str(path) for path in paths]
    enter = QDragEnterEvent(target, Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(window.grid_view.viewport(), enter)
    assert enter.isAccepted() and window.grid_view._replacement_hover_id == original.id
    event = QDropEvent(QPointF(target), Qt.DropAction.CopyAction, mime,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(window.grid_view.viewport(), event)
    assert event.isAccepted() and window.grid_view._replacement_hover_id is None
    assert len(imports) == 2
    dialog = window.findChild(WebHDSearchDialog)
    assert dialog.image.id == original.id
    before = digest(original.file_path)
    _wait(app, dialog.replace_button.isEnabled)
    assert digest(original.file_path) == before
    dialog.actual_button.click()
    _wait(app, lambda: dialog.loaded_candidate is not None)
    assert dialog.after.zoom_factor == 1
    assert dialog.before.zoom_factor == 3

    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.Cancel)
    dialog.replace_button.click()
    assert digest(original.file_path) == before
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.Yes)
    dialog.replace_button.click()
    _wait(app, lambda: not dialog.isVisible())
    updated = store.get_image(original.id)
    assert updated.width == 360
    assert store.get_image(other.id) == other
    menu = window._build_grid_context_menu(selected_images=[updated], context_image=updated)
    assert any(action.data() == 'restore_web_hd' for action in menu.actions())
    monkeypatch.setattr(window, '_start_background_task',
                        type(window)._start_background_task.__get__(window))
    window._restore_hd_file(updated)
    _wait(app, lambda: not window._web_hd_restoring)
    assert store.get_image(original.id).width == 120


def test_temporary_relay_only_serves_one_preview_and_expires(monkeypatch):
    from eidory.core import browser_image_search

    now = time.monotonic()
    monkeypatch.setattr(browser_image_search, 'time', SimpleNamespace(monotonic=lambda: now))
    server = _serve_preview(b'test-pixels', '/opaque-token.jpg', now + 1)
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        assert requests.get(url + '/', timeout=1).status_code == 404
        assert requests.get(url + '/wrong.jpg', timeout=1).status_code == 404
        head = requests.head(url + '/opaque-token.jpg', timeout=1)
        assert head.headers['Content-Type'] == 'image/jpeg' and not head.content
        result = requests.get(url + '/opaque-token.jpg', timeout=1)
        assert result.content == b'test-pixels' and 'no-store' in result.headers['Cache-Control']
        now += 2
        assert requests.get(url + '/opaque-token.jpg', timeout=1).status_code == 404
    finally:
        server.shutdown()
        server.server_close()
