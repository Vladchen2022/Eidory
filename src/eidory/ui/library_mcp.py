from __future__ import annotations

from concurrent.futures import Future, TimeoutError
import json
from weakref import ref

from mcp.server.mcpserver.exceptions import ToolError
from PySide6.QtCore import QObject, QSignalBlocker, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication, QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from eidory.core.library_mcp import LibraryMCPServer, SETTING, connection_token
from eidory.core.library_mcp_results import SearchResults
from eidory.models import ImageItem
from eidory.ui.justified_image_grid import JustifiedImageGridView


class MCPResultsPage(QWidget):
    def __init__(self, thumbnail_size: int):
        super().__init__()
        self.from_conversation = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.return_button = QPushButton()
        self.count_label = QLabel()
        self.compare_button = QPushButton()
        header.addWidget(self.return_button)
        header.addWidget(self.count_label, 1)
        header.addWidget(self.compare_button)
        layout.addLayout(header)
        self.grid = JustifiedImageGridView(thumbnail_size=thumbnail_size, allow_file_operations=False)
        self.grid.selectionSetChanged.connect(self._update_selection)
        layout.addWidget(self.grid, 1)
        self.empty_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter, wordWrap=True)
        layout.addWidget(self.empty_label, 1)
        self.empty_label.hide()
        self.set_language("zh")

    def set_language(self, language: str) -> None:
        self._english = language == "en"
        self.return_button.setText("Back to previous view" if self._english else "返回之前的页面")
        self.compare_button.setText("Compare selected" if self._english else "对比选中图片")
        self.empty_label.setText("No images match these conditions" if self._english else "没有符合这些条件的图片")
        self._update_title()
        self._update_selection()

    def set_images(self, images, *, from_conversation: bool = False) -> None:
        self.from_conversation = from_conversation
        self._update_title()
        self.grid.set_images(images)
        self.grid.setVisible(bool(images))
        self.empty_label.setVisible(not images)
        self._update_selection()

    def _update_title(self) -> None:
        if self.from_conversation:
            self._title = "Conversation results" if self._english else "对话找图结果"
            self.grid.setAccessibleName("Conversation result images" if self._english else "对话找图图片墙")
        else:
            self._title = "MCP results" if self._english else "MCP 搜索结果"
            self.grid.setAccessibleName("MCP result images" if self._english else "MCP 结果图片墙")

    def result_summary(self) -> str:
        count = len(self.grid.images())
        return f"{self._title} · {count} images" if self._english else f"{self._title} · {count} 张"

    def _update_selection(self, *_args) -> None:
        selected = len(self.grid.selected_image_ids())
        summary = self.result_summary()
        self.count_label.setText(f"{summary} · {selected} selected" if self._english else f"{summary} · 已选 {selected} 张")
        self.compare_button.setEnabled(selected >= 2)


class LibraryMCPSettings(QObject):
    _desktop_call = Signal(object, object)
    _reference_saved = Signal(object)

    def __init__(self, window):
        super().__init__(window)
        self._window = ref(window)
        self.results_page = MCPResultsPage(window.thumbnail_size_slider.value())
        self._previous_view = None
        self._previous_scroll = 0
        self._previous_status = ""
        self._results_status = ""
        window.center_result_stack.addWidget(self.results_page)
        window.center_result_stack.currentChanged.connect(self._view_changed)
        self.results_page.return_button.clicked.connect(self.return_to_previous_view)
        self.results_page.compare_button.clicked.connect(self._compare_results)
        self.results_page.grid.imageDoubleClicked.connect(window._open_image_preview)
        self.results_page.grid.imagePreviewRequested.connect(window._open_image_preview)
        self._desktop_call.connect(self._dispatch, Qt.ConnectionType.QueuedConnection)
        self._reference_saved.connect(self._refresh_saved_sets, Qt.ConnectionType.QueuedConnection)
        self.server = LibraryMCPServer(
            window.store, window.search_service, self._library_available,
            show_images=lambda images: self._on_desktop(self.show_results, images),
            show_filtered_images=lambda images, batch: self._on_desktop(self._show_filtered_results, images, batch),
            selected_ids=lambda: self._on_desktop(self.selected_ids),
            reference_saved=self._reference_saved.emit,
        )
        self._token = ""
        self._startup_issue = ""
        self._timer = QTimer(self, interval=100)
        self._timer.timeout.connect(self.refresh)

        layout = window.settings_sections["mcp"]
        self.toggle = QCheckBox()
        self.explanation = QLabel(wordWrap=True)
        self.status = QLabel(wordWrap=True)
        self.address = QLabel()
        self.copy_codex = QPushButton()
        self.copy_lm_studio = QPushButton()
        buttons = QHBoxLayout()
        buttons.addWidget(self.copy_codex)
        buttons.addWidget(self.copy_lm_studio)
        buttons.addStretch()

        layout.addWidget(self.toggle)
        layout.addWidget(self.explanation)
        layout.addWidget(self.status)
        layout.addWidget(self.address)
        layout.addLayout(buttons)
        self.toggle.toggled.connect(self.apply)
        self.copy_codex.clicked.connect(self._copy_codex)
        self.copy_lm_studio.clicked.connect(self._copy_lm_studio)
        self.retranslate()
        self.load()

    def _library_available(self) -> bool:
        window = self._window()
        return window is not None and not (window._closing or window._database_maintenance_active)

    def _on_desktop(self, action, *args):
        future = Future()
        self._desktop_call.emit((action, args), future)
        try:
            return future.result(timeout=4)
        except TimeoutError as exc:
            if future.cancel():
                raise ToolError("The Eidory window is busy. Try again in a moment.") from exc
            return future.result()

    @Slot(object, object)
    def _dispatch(self, call, future) -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            if not self._library_available() or not self.server.ready:
                raise ToolError("The Eidory desktop window is unavailable.")
            action, args = call
            future.set_result(action(*args))
        except Exception as exc:
            future.set_exception(exc)

    def show_results(self, images, *, from_conversation: bool = False, take_focus: bool = True) -> None:
        window = self._window()
        stack = window.center_result_stack
        if stack.currentWidget() is not self.results_page:
            self._previous_view = stack.currentWidget()
            self._previous_scroll = window.grid_view.verticalScrollBar().value()
            self._previous_status = window.statusBar().currentMessage()
        self.results_page.grid.set_thumbnail_size(window.thumbnail_size_slider.value())
        source_changed = self.results_page.from_conversation != from_conversation
        already_open = stack.currentWidget() is self.results_page
        self.results_page.set_images(images, from_conversation=from_conversation)
        self.results_page.grid.verticalScrollBar().setValue(0)
        stack.setCurrentWidget(self.results_page)
        if source_changed and already_open:
            window._enforce_fixed_sidebar_widths()
        self._results_status = self.results_page.result_summary()
        window.statusBar().showMessage(self._results_status)
        if take_focus:
            if window.isMinimized():
                window.showNormal()
            window.raise_()
            window.activateWindow()
            self.results_page.grid.setFocus()

    def _show_filtered_results(self, images: list[ImageItem], batch: SearchResults) -> None:
        window = self._window()
        panel = window.conversation_search
        panel.show_mcp_results(images, batch)
        window.right_tab_widget.setCurrentWidget(panel)
        if not window._sidebar_visible.get(2, True):
            window._set_sidebar_visible(2, True)
        self.show_results(images, from_conversation=True)

    def return_to_previous_view(self) -> None:
        window = self._window()
        if window.center_result_stack.currentWidget() is not self.results_page:
            return
        previous, scroll = self._previous_view, self._previous_scroll
        if previous is None or window.center_result_stack.indexOf(previous) < 0:
            previous = window.grid_view
        window.center_result_stack.setCurrentWidget(previous)
        if previous is window.grid_view:
            previous.restore_scroll_position(scroll)
            previous.setFocus()

    def _view_changed(self, _index: int) -> None:
        window = self._window()
        if window.center_result_stack.currentWidget() is not self.results_page:
            if self._results_status and window.statusBar().currentMessage() == self._results_status:
                window.statusBar().showMessage(self._previous_status)
            self._results_status = ""
            self._previous_view = None

    def selected_ids(self) -> list[int]:
        window = self._window()
        page = window.center_result_stack.currentWidget()
        if page is self.results_page:
            return self.results_page.grid.selected_image_ids()
        if page is window.project_board_view:
            return window.project_board_view.selected_image_ids()
        if page is window.grid_view:
            return window.grid_view.selected_image_ids()
        return []

    def _compare_results(self) -> None:
        self._window()._compare_selected_images(self.results_page.grid.selected_images())

    @Slot(object)
    def _refresh_saved_sets(self, saved) -> None:
        if not self._library_available():
            return
        window = self._window()
        window._refresh_project_sidebar()
        message = (f"Saved search result set · {saved['name']}" if self._english
                   else f"已保存搜索结果集 · {saved['name']}")
        window.statusBar().showMessage(message, 5000)

    def load(self) -> None:
        enabled = self._window().store.get_setting(SETTING, "0") == "1"
        with QSignalBlocker(self.toggle):
            self.toggle.setChecked(enabled)
        self._apply(enabled)

    def apply(self, enabled: bool) -> None:
        self._window().store.set_setting(SETTING, "1" if enabled else "0")
        self._apply(enabled)

    def _apply(self, enabled: bool) -> None:
        self._startup_issue = ""
        if not enabled:
            self.server.stop()
        elif not self.server.running:
            try:
                self._token = connection_token(self._window().paths.data_dir)
                self.server.start(self._token)
            except (OSError, ValueError) as exc:
                self._startup_issue = str(exc)
        self.refresh()

    def retranslate(self) -> None:
        self._english = self._window().current_language == "en"
        self.results_page.set_language(self._window().current_language)
        self.toggle.setText("Enable local MCP" if self._english else "启用本机 MCP")
        self.explanation.setText(
            "Search, preview and refine library images from a connected assistant. Confirm an ordered selection to save it as a Search Result Set."
            if self._english else "允许连接的助手搜索、预览和筛选图库图片，并在你确认清单后保存为搜索结果集。"
        )
        self.copy_codex.setText("Copy Codex config" if self._english else "复制 Codex 配置")
        self.copy_lm_studio.setText("Copy LM Studio config" if self._english else "复制 LM Studio 配置")
        self.refresh()

    def refresh(self) -> None:
        enabled = self.toggle.isChecked()
        ready = enabled and self.server.ready
        self.copy_codex.setEnabled(ready)
        self.copy_lm_studio.setEnabled(ready)
        self.address.setText(self.server.endpoint if ready else "")
        self.address.setVisible(ready)
        if not enabled:
            text = "Off" if self._english else "已关闭"
        elif ready:
            text = "Running · 9 tools" if self._english else "已启动 · 9 个工具"
        elif issue := self._startup_issue or self.server.error:
            text = f"MCP could not start. {issue}" if self._english else f"MCP 启动失败。{issue}"
        else:
            text = "Starting…" if self._english else "正在启动…"
        self.status.setText(text)
        starting = enabled and not ready and not (self._startup_issue or self.server.error)
        stopping = not enabled and self.server.running
        self.toggle.setEnabled(not stopping)
        if starting or stopping:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def _copy_codex(self) -> None:
        config = (
            '[mcp_servers.eidory]\n'
            f'url = "{self.server.endpoint}"\n'
            f'http_headers = {{ Authorization = "Bearer {self._token}" }}\n'
            'tool_timeout_sec = 60\n'
        )
        QApplication.clipboard().setText(config)

    def _copy_lm_studio(self) -> None:
        QApplication.clipboard().setText(json.dumps({
            "mcpServers": {
                "eidory": {
                    "url": self.server.endpoint,
                    "headers": {"Authorization": f"Bearer {self._token}"},
                },
            },
        }, indent=2))
