from __future__ import annotations

from html import escape
import logging
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from eidory.core.conversation_search import ConversationSearchError, LibraryScope, SearchCommand, SearchTurn, run_command
from eidory.core.library_mcp_results import SearchResults
from eidory.core.library_search import refresh_ranked_images, search_exclusions
from eidory.core.llm_provider import LLMProviderError
from eidory.models import ImageItem


LOGGER = logging.getLogger(__name__)


class SearchComposer(QPlainTextEdit):
    sendRequested = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.sendRequested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)


class ConversationSearchPanel(QWidget):
    finished = Signal(object, object, object, bool)

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.current: SearchTurn | None = None
        self.undo_target: SearchTurn | None = None
        self._previous_request = ''
        self._request: Event | None = None
        self._fallback: tuple[str, LibraryScope] | None = None
        self._view_at_submit = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.history = QTextBrowser()
        self.history.setOpenLinks(False)
        self.history.document().setMaximumBlockCount(120)
        layout.addWidget(self.history, 1)

        self.results_button = QPushButton()
        self.undo_button = QPushButton()
        actions = QHBoxLayout()
        actions.addWidget(self.results_button)
        actions.addWidget(self.undo_button)
        actions.addStretch(1)
        layout.addLayout(actions)

        self.fallback_button = QPushButton()
        layout.addWidget(self.fallback_button)
        self.status = QLabel(wordWrap=True)
        self.status.setProperty('role', 'muted')
        layout.addWidget(self.status)
        self.input = SearchComposer()
        self.input.setTabChangesFocus(True)
        self.input.setMaximumHeight(86)
        layout.addWidget(self.input)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_button = QPushButton()
        self.send_button = QPushButton()
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.send_button)
        layout.addLayout(footer)

        self.input.sendRequested.connect(self.submit)
        self.input.textChanged.connect(self._update_controls)
        self.send_button.clicked.connect(self.submit)
        self.cancel_button.clicked.connect(self.cancel)
        self.results_button.clicked.connect(self._show_current)
        self.undo_button.clicked.connect(self.undo_refinement)
        self.fallback_button.clicked.connect(self._direct_search)
        self.finished.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        window.center_result_stack.currentChanged.connect(self._update_controls)
        self.retranslate()

    def _text(self, chinese: str, english: str) -> str:
        return english if self.window.current_language == 'en' else chinese

    def retranslate(self) -> None:
        tabs = self.window.right_tab_widget
        index = tabs.indexOf(self)
        if index >= 0:
            tabs.setTabText(index, self._text('找图', 'Find'))
            tabs.setTabToolTip(index, self._text('对话找图', 'Find images in conversation'))
        self.history.setAccessibleName(self._text('找图对话', 'Image search conversation'))
        self.input.setAccessibleName(self._text('找图请求', 'Image search request'))
        self.input.setPlaceholderText(self._text('描述你要找的图片，按回车发送', 'Describe what you want to find and press Return'))
        self.input.setToolTip(self._text('回车发送，Shift + 回车换行', 'Return to send, Shift + Return for a new line'))
        self.send_button.setText(self._text('发送', 'Send'))
        self.cancel_button.setText(self._text('取消', 'Cancel'))
        self.results_button.setText(self._text('显示结果', 'Show results'))
        self.undo_button.setText(self._text('撤回上次筛选', 'Undo last refinement'))
        self.fallback_button.setText(self._text('用原句搜索', 'Search original text'))
        if self.history.document().isEmpty() or not self._previous_request:
            self.history.setPlainText(self._text('可以试试「在全部图库找 8 张有士兵的战斗场景，排除单人肖像」。',
                                                 'Try “Find 8 battle scenes with soldiers in the whole library, excluding solo portraits.”'))
        self._update_controls()

    def _update_controls(self, *_args) -> None:
        busy = self._request is not None
        self.send_button.setEnabled(not busy and bool(self.input.toPlainText().strip()))
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(busy and not self._request.is_set())
        self.status.setVisible(bool(self.status.text()))
        self.fallback_button.setVisible(self._fallback is not None and not busy)
        self.results_button.setVisible(self.current is not None and not self._showing_chat_results())
        self.results_button.setEnabled(not busy)
        self.undo_button.setVisible(self.undo_target is not None)
        self.undo_button.setEnabled(not busy)

    def _showing_chat_results(self) -> bool:
        return self.window._in_mcp_results() and self.window.library_mcp.results_page.from_conversation

    def _append(self, speaker: str, message: str) -> None:
        body = escape(message).replace('\n', '<br>')
        self.history.append(f'<p style="margin-bottom: 8px"><b>{escape(speaker)}</b><br>{body}</p>')
        scroll = self.history.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def _scope(self) -> LibraryScope:
        if self._showing_chat_results() and self.current is not None:
            return self.current.scope
        w = self.window
        folder_id = w._selected_collection_id()
        if folder_id is not None:
            return LibraryScope(w._collection_path_text(folder_id), collection_id=folder_id)
        prefix = w._selected_folder_path_prefix()
        if prefix:
            return LibraryScope(Path(prefix).name or prefix, folder_path_prefix=prefix)
        virtual = w._selected_virtual_filter()
        if virtual:
            return LibraryScope(w._virtual_filter_label(virtual), virtual_filter=virtual)
        return self._all_scope()

    def _all_scope(self) -> LibraryScope:
        return LibraryScope(self._text('全部图库', 'Whole library'))

    @Slot()
    def submit(self) -> None:
        if self._request is not None:
            return
        prompt = self.input.toPlainText().strip()
        if not prompt:
            return
        if len(prompt) > 500:
            self.status.setText(self._text('请把找图请求缩短到 500 字以内。', 'Keep the request within 500 characters.'))
            self._update_controls()
            return
        if self._start(prompt, self._scope()):
            self.input.clear()
            self.input.setFocus()

    @Slot()
    def _direct_search(self) -> None:
        if self._fallback is None or self._request is not None:
            return
        self._start(*self._fallback, direct=True)

    def _start(self, prompt: str, scope: LibraryScope, *, direct: bool = False) -> bool:
        w = self.window
        if w._closing or w._database_maintenance_active:
            self.status.setText(self._text('图库维护中，请稍后再试。', 'The library is under maintenance. Try again shortly.'))
            self._update_controls()
            return False
        stop = self._request = Event()
        self._view_at_submit = (w.center_result_stack.currentWidget(), self._scope(), w.semantic_search_revision)
        previous = self.current
        selected = tuple(w.library_mcp.selected_ids())
        all_scope = self._all_scope()
        context = {'language': w.current_language, 'current_folder': scope.label, 'selected_count': len(selected),
                   'previous_request': self._previous_request, 'previous_result': previous.model_context() if previous else None}
        provider = None if direct else w._make_llm_provider('lm_studio')
        if provider is not None:
            provider.cancel_event = stop
            provider.timeout_seconds = 30
        self._fallback = None
        self.status.setText(self._text('正在搜索图库…', 'Searching the library…') if direct
                            else self._text('正在理解请求并找图…', 'Interpreting the request and searching…'))
        self._update_controls()

        def work():
            try:
                command = SearchCommand('search', include=prompt) if direct else provider.conversation_search_command(prompt, context)
            except LLMProviderError:
                self.finished.emit(stop, None, None, True)
                return
            except Exception:
                LOGGER.exception('Conversation search model request failed')
                self.finished.emit(stop, None, None, True)
                return
            try:
                result = None
                if not stop.is_set():
                    result = command if command.action == 'clarify' else run_command(
                        w.store, w.search_service, command, current_scope=scope, all_scope=all_scope,
                        previous=previous, selected=selected,
                    )
                self.finished.emit(stop, result, None, False)
            except ConversationSearchError as exc:
                self.finished.emit(stop, None, exc, False)
            except Exception:
                LOGGER.exception('Conversation library search failed')
                self.finished.emit(stop, None, None, False)

        if not w._start_background_task(work, name='search-conversation'):
            self._request = None
            self.status.clear()
            self._update_controls()
            return False
        if not self._previous_request:
            self.history.clear()
        self._previous_request = prompt
        self._pending_search = (prompt, scope)
        self._append('Eidory' if direct else self._text('你', 'You'),
                     self._text('按原句进行语义搜索', 'Searching the original text directly') if direct else prompt)
        return True

    @Slot(object, object, object, bool)
    def _finish(self, stop: Event, result, error, model_failure: bool) -> None:
        if stop is not self._request or self.window._closing:
            return
        self._request = None
        self.status.clear()
        if stop.is_set():
            self.status.setText(self._text('已取消', 'Canceled'))
        elif model_failure:
            self._fallback = self._pending_search
            message = self._text('无法从 LM Studio 取得找图条件。可以用原句搜索，或检查本地服务和模型后重试。',
                                 'LM Studio did not return search conditions. Search the original text or check the server and model before retrying.')
            self._append('Eidory', message)
        elif isinstance(result, SearchCommand):
            self._append('Eidory', result.message or self._text('请再描述一下你要找的图片。', 'Describe the images you want to find.'))
        elif isinstance(result, SearchTurn):
            w = self.window
            still_here = self._view_at_submit == (w.center_result_stack.currentWidget(), self._scope(), w.semantic_search_revision)
            self.undo_target = self.current if result.command.action == 'refine' else None
            self.current = result
            self._append('Eidory', self._describe(result))
            if still_here and w.right_tab_widget.currentWidget() is self:
                self._show_current()
        else:
            message = self._text(str(error), error.english) if isinstance(error, ConversationSearchError) else self._text(
                '图库搜索失败，请查看模型或语义索引状态。', 'Search failed. Check the model or semantic index status.')
            self._append('Eidory', message)
        self._view_at_submit = None
        self._update_controls()

    def _describe(self, result: SearchTurn) -> str:
        images = len(result.images)
        lines = [self._text(f'找到 {images} 张', f'Found {images} images')]
        if result.base_count is not None:
            lines.append(self._text(f'范围 › 上一批 {result.base_count} 张', f'Scope › Previous {result.base_count} images'))
        else:
            lines.append(self._text(f'范围 › {result.scope.label}', f'Scope › {result.scope.label}'))
        if result.applied_filters is not None:
            for section, chinese, english in (('keep', '保留', 'Keep'), ('exclude', '排除', 'Exclude')):
                groups = result.applied_filters[section]
                for index, group in enumerate(groups, 1):
                    mode = self._text('全部满足', 'all match') if group['match_mode'] == 'all' else self._text('任一满足', 'any match')
                    heading = self._text(f'{chinese}第 {index} 组', f'{english} group {index}') if len(groups) > 1 else self._text(chinese, english)
                    lines.append(f'{heading}（{mode}）')
                    for rule in group['conditions']:
                        text = self._text(rule['label'], rule['label_en'])
                        if rule['strength'] is not None:
                            text += self._text(f' · 强度 {rule["strength"]}', f' · strength {rule["strength"]}')
                        lines.append(f'　{text}')
        return '\n'.join(lines)

    def show_mcp_results(self, images: list[ImageItem], batch: SearchResults) -> None:
        self.cancel()
        scope = LibraryScope(batch.get('scope_label') or self._all_scope().label, collection_id=batch['folder_id'])
        self.current = SearchTurn(SearchCommand('search'), scope, images, base_count=batch.get('base_count'),
                                  applied_filters=batch.get('applied_filters'))
        self.undo_target = None
        if not self._previous_request:
            self.history.clear()
        self._previous_request = self._text('通过 MCP 打开的筛选结果', 'Filtered results opened through MCP')
        self._fallback = None
        self._append('MCP', self._describe(self.current))
        self._update_controls()

    @Slot()
    def _show_current(self) -> None:
        if self.current is None or self.window._database_maintenance_active:
            return
        w = self.window
        try:
            images = refresh_ranked_images(w.store, self.current.images, **search_exclusions(w.store))
        except Exception:
            LOGGER.exception('Could not refresh conversation search results')
            self.status.setText(self._text('暂时无法显示结果，请稍后重试。', 'Could not show the results. Try again shortly.'))
            self._update_controls()
            return
        w.library_mcp.show_results(images, from_conversation=True, take_focus=False)
        self._update_controls()

    @Slot()
    def undo_refinement(self) -> None:
        if self._request is not None or self.undo_target is None:
            return
        self.current, self.undo_target = self.undo_target, None
        self._show_current()
        self._append('Eidory', self._text('已恢复上次筛选前的结果。', 'Restored the results from before the last refinement.'))

    @Slot()
    def cancel(self) -> None:
        if self._request is not None:
            self._request.set()
            self.status.setText(self._text('正在取消…', 'Canceling…'))
            self._update_controls()

    def reset(self) -> None:
        if self._request is not None:
            self._request.set()
        self._request = None
        self._view_at_submit = None
        self._fallback = None
        self._previous_request = ''
        self.current = self.undo_target = None
        self.status.clear()
        self.input.clear()
        self.retranslate()
