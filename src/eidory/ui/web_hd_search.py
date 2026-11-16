"""Photo wall entry for reverse search, visual comparison and reversible replacement."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from urllib.parse import urlsplit

from PySide6.QtCore import QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from eidory.core.browser_image_search import BrowserImageSearch, start_browser_image_search
from eidory.core.web_hd_search import (
    MAX_CANDIDATES, load_candidate, prepare_query, replace_with_candidate, search_configured_provider,
)
from eidory.core.web_search_credentials import environment_key, has_saved_key, set_saved_key
from eidory.ui.board_image_loader import BoardImageLoader
from eidory.ui.image_preview_dialog import PreviewImageView


def _dimensions(size):
    return f'{size[0]:,} × {size[1]:,}'


class WebSearchSettings(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel('高清搜图 · 可选的 Cloud Vision'))
        info = QLabel('浏览器中的 Google 搜图无需密钥。如果希望在 Eidory 内查看候选，可另行配置 Cloud Vision。')
        info.setWordWrap(True)
        layout.addWidget(info)

        row = QHBoxLayout()
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_input.setAccessibleName('Google Cloud Vision API 密钥')
        self.key_input.setPlaceholderText('输入 Google Cloud Vision API 密钥')
        row.addWidget(self.key_input, 1)
        self.save_button = QPushButton('保存密钥')
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save)
        self.key_input.textChanged.connect(lambda value: self.save_button.setEnabled(bool(value.strip())))
        self.key_input.returnPressed.connect(self._save)
        row.addWidget(self.save_button)
        layout.addLayout(row)

        links = QHBoxLayout()
        self.remove_button = QPushButton('移除已保存密钥')
        self.remove_button.clicked.connect(self._remove)
        links.addWidget(self.remove_button)
        help_button = QPushButton('查看配置说明')
        help_button.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl('https://cloud.google.com/vision/docs/detecting-web')))
        links.addWidget(help_button)
        links.addStretch()
        layout.addLayout(links)
        self.state = QLabel()
        self.state.setWordWrap(True)
        layout.addWidget(self.state)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh()

    def hideEvent(self, event):
        self.key_input.clear()
        super().hideEvent(event)

    def _refresh(self, message=''):
        try:
            saved = has_saved_key()
            self.remove_button.setVisible(saved)
            if environment_key():
                status = '正在使用环境变量提供的密钥。'
            else:
                status = '密钥已保存。' if saved else '尚未配置。'
            self.state.setText(message or status)
        except ValueError as error:
            self.remove_button.hide()
            self.state.setText(str(error))

    def _save(self):
        key = self.key_input.text().strip()
        if not key:
            return
        if not key.isascii() or any(character.isspace() for character in key):
            self.state.setText('密钥中不能包含空格或换行。')
            return
        try:
            set_saved_key(key)
        except ValueError as error:
            self.state.setText(str(error))
            return
        self.key_input.clear()
        self._refresh('已存入 Mac 钥匙串。')

    def _remove(self):
        try:
            set_saved_key('')
        except ValueError as error:
            self.state.setText(str(error))
            return
        self.key_input.clear()
        self._refresh()


class CandidatePreview(PreviewImageView):
    candidateDropped = Signal(QUrl)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)

    @staticmethod
    def _drop_url(event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and (urls[0].isLocalFile() or urls[0].scheme() in ('https', 'http')):
            return urls[0]
        return None

    def dragEnterEvent(self, event):
        if self._drop_url(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        url = self._drop_url(event)
        if url:
            event.acceptProposedAction()
            self.candidateDropped.emit(url)
        else:
            event.ignore()


class WebHDSearchDialog(QDialog):
    completed = Signal(object, object)

    def __init__(self, window, image, *, candidate_file='', open_google=False):
        super().__init__(window)
        self.w = window
        self.image = image
        self.query = None
        self.compare_only = bool(candidate_file)
        self.initial_candidate_file = candidate_file
        self.open_google = open_google
        self.candidates = []
        self.busy = self.writing = self.closed = self.syncing = False
        self.full_resolution = False
        self.loaded_candidate = None
        self.cancelled = Event()
        self.scratch = TemporaryDirectory(prefix='eidory-web-hd-')
        self.directory = Path(self.scratch.name)
        self.loader = BoardImageLoader(self)
        self.loader.loaded.connect(self._preview_loaded)
        self.completed.connect(self._completed)
        self.finished.connect(self._finished)
        self.replacements = window.image_upscaler.replacements

        self.setWindowTitle('对比并替换原图' if candidate_file else '搜索高清图片')
        self.resize(1140, 740)
        self.setMinimumSize(700, 480)
        layout = QVBoxLayout(self)
        tools = QHBoxLayout()
        self.search_button = self._button(tools, '用 Google 搜图 ↗', self._search_in_browser)
        self.search_button.setToolTip('通过 Pinggy 临时链接把不含拍摄信息的预览交给 Google Lens。无需 API 密钥。')
        self.search_button.setVisible(not self.compare_only)
        self.cloud_search_button = self._button(tools, '在软件内搜索', self._search)
        self.cloud_search_button.setToolTip('使用已配置的 Google Cloud Vision 查找高清候选')
        try:
            cloud_configured = bool(environment_key() or has_saved_key())
        except ValueError:
            cloud_configured = False
        self.cloud_search_button.setVisible(not self.compare_only and cloud_configured)
        self.cloud_configured = cloud_configured
        tools.addStretch()
        self.url_button = self._button(tools, '粘贴图片链接…', self._add_url)
        self.url_button.setVisible(not self.compare_only)
        self.file_button = self._button(tools, '导入候选文件…', self._add_file)
        layout.addLayout(tools)

        panels = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        self.original_label = QLabel(image.file_name)
        self.original_label.setTextFormat(Qt.TextFormat.PlainText)
        self.original_label.setToolTip(image.file_path)
        left.addWidget(self.original_label)
        self.choices = QComboBox()
        self.choices.setAccessibleName('高清候选')
        self.choices.currentIndexChanged.connect(self._select_candidate)
        right.addWidget(self.choices)
        self.before, self.after = PreviewImageView(), CandidatePreview()
        self.after.candidateDropped.connect(self._drop_candidate)
        self.before.setAccessibleName('图库原图')
        self.after.setAccessibleName('高清候选预览')
        self.before.set_message('正在读取原图…')
        self.after.set_message('可把候选图片拖到这里')
        left.addWidget(self.before, 1)
        right.addWidget(self.after, 1)
        panels.addLayout(left, 1)
        panels.addLayout(right, 1)
        layout.addLayout(panels, 1)

        footer = QHBoxLayout()
        self.fit_button = self._button(footer, '适应窗口', self._fit)
        self.actual_button = self._button(footer, '候选 100%', self._actual)
        self.source_button = self._button(footer, '打开来源', self._open_source)
        footer.addStretch()
        self.replace_button = self._button(footer, '替换原图…', self._replace)
        self.replace_button.setProperty('primary', True)
        self.close_button = self._button(footer, '关闭', self.reject)
        layout.addLayout(footer)
        self.status = QLabel('正在读取原图…')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(self.status.fontMetrics().lineSpacing() * 2)
        layout.addWidget(self.status)
        for index, view in enumerate((self.before, self.after)):
            view.zoomChanged.connect(lambda zoom, fit, i=index: self._sync_zoom(i, zoom, fit))
            for bar in (view.horizontalScrollBar(), view.verticalScrollBar()):
                bar.valueChanged.connect(lambda _value, i=index: self._sync_pan(i))
        self._refresh()
        self._run(lambda: prepare_query(image.file_path), self._query_ready)

    @staticmethod
    def _button(layout, label, slot):
        button = QPushButton(label)
        button.setAutoDefault(False)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return button

    def _refresh(self):
        ready = self.query is not None and not self.busy
        self.search_button.setEnabled(ready)
        self.cloud_search_button.setEnabled(ready)
        can_add = ready and len(self.candidates) < MAX_CANDIDATES
        self.url_button.setEnabled(can_add)
        self.file_button.setEnabled(can_add)
        self.after.viewport().setAcceptDrops(can_add)
        self.choices.setEnabled(bool(self.candidates) and not self.writing)
        candidate = self.choices.currentData()
        self.fit_button.setEnabled(self.query is not None)
        self.actual_button.setEnabled(candidate is not None and not self.writing)
        self.source_button.setVisible(bool(self._source_url(candidate)))
        self.replace_button.setEnabled(ready and candidate is not None and self.loaded_candidate == candidate.path)
        self.close_button.setEnabled(not self.writing)

    def _run(self, operation, callback, *, writing=False):
        if self.busy or self.w._closing:
            return
        self.busy, self.writing = True, writing
        self._refresh()

        def worker():
            try:
                result = operation()
            except InterruptedError:
                result = None
            except Exception as exc:
                result = exc
            self.completed.emit(callback, result)

        if not self.w._start_background_task(worker, name='search-web-hd' if not writing else 'replace-web-hd'):
            self.busy = self.writing = False
            self.status.setText('数据库维护中，请稍后重试。')
            self._refresh()

    def _completed(self, callback, result):
        self.busy = self.writing = False
        if self.closed:
            if isinstance(result, BrowserImageSearch):
                result.close()
            self._dispose()
            return
        if isinstance(result, Exception):
            self.status.setText(str(result))
        elif result is not None:
            callback(result)
        self._refresh()

    def _query_ready(self, query):
        self.query = query
        self.original_label.setText(f'原图 · {_dimensions(query.size)} · {self.image.file_name}')
        self.loader.request(('before', query.checksum), [str(query.path)], 2600, urgent=True)
        if self.initial_candidate_file:
            path, self.initial_candidate_file = self.initial_candidate_file, ''
            self._load_candidate(file=path)
        else:
            self.status.setText('Google 搜图会通过临时链接发送不含拍摄信息的预览。下载高清版后，可拖到图片墙的原图上。')
            if self.open_google:
                self._search_in_browser()

    def _search_in_browser(self):
        self.status.setText('正在为 Google Lens 准备临时预览…')
        self._run(lambda: start_browser_image_search(self.query.upload, self.cancelled.is_set), self._open_browser)

    def _open_browser(self, search):
        if self.w._closing or not QDesktopServices.openUrl(QUrl(search.url)):
            search.close()
            self.status.setText('无法打开默认浏览器，请检查系统的浏览器设置后重试。')
            return
        previous = getattr(self.w, '_web_hd_browser_search', None)
        self.w._web_hd_browser_search = search
        if previous:
            previous.close()
        message = '已打开 Google 搜图。下载高清版后，将文件拖到原缩略图上。'
        self.status.setText(message)
        self.w.statusBar().showMessage(message, 8000)
        if not self.cloud_configured:
            self.accept()

    def _search(self):
        self.status.setText('正在联网搜索并核对网上的原图副本…')
        self._run(lambda: search_configured_provider(self.query, self.directory, self.cancelled.is_set),
                  self._searched)

    def _searched(self, result):
        candidates, checked = result
        added = self._add_candidates(candidates)
        if self.candidates:
            self.status.setText(f'核对了 {checked} 条链接，新增 {added} 张高清候选。请对比细节后再决定替换。')
        else:
            self.status.setText('未找到可下载且画面一致的更高分辨率版本。也可以导入手头的候选。')

    def _drop_candidate(self, url):
        if self.query is None or self.busy or len(self.candidates) >= MAX_CANDIDATES:
            return
        if url.isLocalFile():
            self._load_candidate(file=url.toLocalFile())
        else:
            self._load_candidate(url=url.toString())

    def _add_url(self):
        initial = QApplication.clipboard().text().strip()
        url, confirmed = QInputDialog.getText(self, '添加高清候选', '粘贴图片文件的直链', text=initial if initial.startswith(('https://', 'http://')) else '')
        if confirmed and url.strip():
            self._load_candidate(url=url.strip())

    def _add_file(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择高清候选', '', '图片 (*.png *.jpg *.jpeg *.webp *.avif)')
        if path:
            self._load_candidate(file=path)

    def _load_candidate(self, **source):
        self.status.setText('正在读取候选并比较完整画面…')
        self._run(lambda: load_candidate(self.query, self.directory, cancelled=self.cancelled.is_set, **source),
                  self._imported)

    def _imported(self, candidate):
        added = self._add_candidates([candidate])
        self.status.setText('候选已就绪。请放大查看细节后再决定替换。' if added else '此文件已在候选列表中。')

    def _add_candidates(self, candidates):
        seen = {item.checksum for item in self.candidates}
        added = 0
        for item in candidates:
            if item.checksum in seen or len(self.candidates) >= MAX_CANDIDATES:
                item.path.unlink(missing_ok=True)
                continue
            self.candidates.append(item)
            seen.add(item.checksum)
            added += 1
        if not added:
            return 0
        self.candidates.sort(key=lambda item: item.size[0] * item.size[1], reverse=True)
        self.choices.blockSignals(True)
        self.choices.clear()
        for index, item in enumerate(self.candidates, start=1):
            host = urlsplit(item.source).hostname if item.source.startswith(('http://', 'https://')) else None
            self.choices.addItem(f'{index} · {_dimensions(item.size)} · {host or item.source}', item)
        self.choices.setCurrentIndex(0)
        self.choices.blockSignals(False)
        self._select_candidate()
        return added

    def _select_candidate(self, *_):
        candidate = self.choices.currentData()
        self.loaded_candidate = None
        self.full_resolution = False
        self.after.set_message('正在读取候选…' if candidate else '可把候选图片拖到这里')
        if candidate:
            self.loader.request(('after', candidate.path, False), [str(candidate.path)], 2000, urgent=True)
        self._refresh()

    def _preview_loaded(self, token, pixels, _path):
        if token[0] == 'before':
            if self.query and token[1] == self.query.checksum:
                self._show_pixels(self.before, pixels, self.query.size)
            return
        candidate = self.choices.currentData()
        if not candidate or token[1] != candidate.path or token[2] != self.full_resolution:
            return
        self._show_pixels(self.after, pixels, candidate.size, actual=self.full_resolution)
        self.loaded_candidate = candidate.path if not pixels.isNull() else None
        if self.full_resolution:
            self._sync_zoom(1, 1., False)
            self._sync_pan(1)
        self._refresh()

    @staticmethod
    def _show_pixels(view, pixels, size, *, actual=False):
        if pixels.isNull():
            view.set_message('无法预览此图片')
            return
        view.set_pixmap(QPixmap.fromImage(pixels), original_width=size[0], original_height=size[1],
                        fit_to_window=not actual, zoom_factor=1.)

    def _fit(self):
        if self.choices.currentData() and self.full_resolution and not self.loaded_candidate:
            self._select_candidate()
        self.before.fit_image_to_window()
        self.after.fit_image_to_window()

    def _actual(self):
        candidate = self.choices.currentData()
        if self.full_resolution and self.loaded_candidate:
            self.after.set_actual_size()
            return
        self.full_resolution = True
        self.loaded_candidate = None
        self.after.set_message('正在读取完整分辨率…')
        self.loader.request(('after', candidate.path, True), [str(candidate.path)], 0, urgent=True)
        self._refresh()

    def _sync_zoom(self, index, zoom, fit):
        candidate = self.choices.currentData()
        if self.syncing or not self.query or not candidate:
            return
        self.syncing = True
        try:
            other = self.after if index == 0 else self.before
            if fit:
                other.fit_image_to_window(emit=False)
            else:
                widths = self.query.size[0], candidate.size[0]
                other.set_zoom_factor(zoom * widths[index] / widths[1-index], emit=False)
        finally:
            self.syncing = False

    def _sync_pan(self, index):
        if self.syncing or not self.loaded_candidate:
            return
        views = self.before, self.after
        self.syncing = True
        try:
            ratio = views[index]._current_center_ratio()
            if ratio:
                views[1-index]._center_on_ratio(ratio)
        finally:
            self.syncing = False

    @staticmethod
    def _source_url(candidate):
        if candidate:
            for url in (candidate.page, candidate.source):
                try:
                    parts = urlsplit(url)
                except ValueError:
                    continue
                if parts.scheme in {'https', 'http'} and parts.hostname and parts.username is None:
                    return url
        return ''

    def _open_source(self):
        url = self._source_url(self.choices.currentData())
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _replace(self):
        candidate = self.choices.currentData()
        if not candidate or self.loaded_candidate != candidate.path:
            return
        button = QMessageBox.question(self, '替换原图', f'{self.image.file_name}\n'
                                     f'{_dimensions(self.query.size)} → {_dimensions(candidate.size)}\n\n'
                                     '原文件会备份，标签、标注、向量、AI 信息和项目关联会保留。',
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                     QMessageBox.StandardButton.Cancel)
        if button == QMessageBox.StandardButton.Yes:
            self.status.setText('正在备份和替换原图…')
            self._run(lambda: replace_with_candidate(self.replacements, self.image.id, self.query,
                                                     candidate, self.directory), self._media_changed, writing=True)

    def _media_changed(self, image):
        self.w.image_upscaler.media_changed(image)
        self.w.statusBar().showMessage('图片文件已更新，图库信息保留。', 6000)
        self.accept()

    def done(self, result):
        if not self.writing:
            super().done(result)

    def _finished(self, *_):
        self.closed = True
        self.cancelled.set()
        self.loader.stop()
        if not self.busy:
            self._dispose()

    def _dispose(self):
        if self.loader.pool.activeThreadCount():
            QTimer.singleShot(40, self._dispose)
            return
        self.scratch.cleanup()
        self.deleteLater()
