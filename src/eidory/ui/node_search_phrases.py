from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from eidory.core.creative_entries import name_key
from eidory.core.search_targets import MAX_SEARCH_PHRASES, clean_search_phrases, node_search_phrases
from eidory.ui.edit_history import undoable
from eidory.ui.wrapping_layout import WrappingLayout


class NodeSearchPhrases(QWidget):
    finished = Signal(int, str, object)

    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.pending = None
        self.rendered = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel('找图关键词'), 1)
        self.suggest = QPushButton('AI 建议关键词')
        self.suggest.clicked.connect(lambda: self.request())
        header.addWidget(self.suggest)
        self.add = QPushButton('＋ 添加')
        self.add.setAccessibleName('添加找图关键词')
        self.add.clicked.connect(lambda: self.edit())
        header.addWidget(self.add)
        layout.addLayout(header)
        self.chips = QWidget()
        self.chips.setLayout(WrappingLayout())
        layout.addWidget(self.chips)
        self.hint = QLabel()
        self.hint.setProperty('role', 'muted')
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.hide()
        layout.addWidget(self.feedback)
        search = QHBoxLayout()
        search.addStretch(1)
        search.addWidget(flow.document_search)
        layout.addLayout(search)
        self.finished.connect(self.receive)

    @property
    def w(self):
        return self.flow.w

    def values(self, node_id):
        return node_search_phrases(self.w.workflow_upgrade.state.options(node_id))

    def refresh(self, node):
        self.setVisible(bool(node))
        if not node:
            return
        if not self.rendered or self.rendered[0] != node.id:
            self.feedback.hide()
        values, _ = self.values(node.id)
        self.flow.document_search.setText(f'用这 {len(values)} 个关键词找参考' if values else '用这段构思找参考')
        self.add.setEnabled(len(values) < MAX_SEARCH_PHRASES)
        self.suggest.setEnabled(self.pending is None and len(values) < MAX_SEARCH_PHRASES)
        self.suggest.setText('正在建议…' if self.pending == node.id else 'AI 建议关键词')
        if self.rendered == (node.id, values):
            return
        self.rendered = (node.id, values)
        self.hint.setText('第一条优先，适合写整体画面。点词编辑，点 × 移除。' if values
                          else '可以手动添加，或从正文生成建议。没有关键词时按正文找图。')
        chips = self.chips.layout()
        while chips.count():
            widget = chips.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for phrase in values:
            chip = QWidget()
            row = QHBoxLayout(chip)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(2)
            edit = QPushButton(phrase)
            edit.setText(edit.fontMetrics().elidedText(phrase, Qt.TextElideMode.ElideRight, 240))
            edit.setAccessibleName(phrase)
            edit.setToolTip(phrase)
            edit.clicked.connect(lambda _, value=phrase: self.edit(value))
            row.addWidget(edit)
            remove = QPushButton('×')
            remove.setAccessibleName('移除关键词：' + phrase)
            remove.setToolTip(remove.accessibleName())
            remove.clicked.connect(lambda _, value=phrase: self.remove(value))
            row.addWidget(remove)
            chips.addWidget(chip)
        self.chips.setVisible(bool(values))

    def message(self, text):
        self.feedback.setText(text)
        self.feedback.setVisible(bool(text))

    @undoable('修改找图关键词')
    def save(self, node, values, removed):
        self.w.workflow_upgrade.state.update_search_targets(
            node.id, phrases={'values': values, 'removed': sorted(removed)})
        self.flow.cw.invalidate_entry_search(node.id)
        self.flow.refresh()

    def edit(self, old=None):
        node = self.w._current_creative_node()
        if not node:
            return
        text, ok = QInputDialog.getText(self.w, '编辑找图关键词' if old else '添加找图关键词',
                                         '描述一个可见的画面或细节', QLineEdit.EchoMode.Normal, old or '')
        clean = clean_search_phrases([text])
        if not ok or not clean:
            return
        values, removed = self.values(node.id)
        phrase = clean[0]
        if phrase == old:
            return
        key = name_key(phrase)
        if any(name_key(value) == key for value in values if value != old):
            self.message('这个关键词已经在列表里。')
            return
        if old in values:
            values[values.index(old)] = phrase
            removed.add(name_key(old))
        elif len(values) < MAX_SEARCH_PHRASES:
            values.append(phrase)
        else:
            return
        removed.discard(key)
        self.save(node, values, removed)
        self.message('')

    def remove(self, phrase):
        node = self.w._current_creative_node()
        if node:
            values, removed = self.values(node.id)
            if phrase in values:
                values.remove(phrase)
                removed.add(name_key(phrase))
                self.save(node, values, removed)
                self.message('')

    def request(self):
        w = self.w
        if self.pending is not None:
            return
        w.workflow_upgrade.flush()
        node = w._current_creative_node()
        if not node or not node.parent_id or not self.is_editing():
            return
        values, _ = self.values(node.id)
        if len(values) >= MAX_SEARCH_PHRASES:
            return
        note = self.flow.planning_note(node)
        if not note:
            self.message('先写下构思，再让 AI 建议关键词。')
            return
        provider = w._make_llm_provider()
        imagination = w.creative_node_imagination_slider.value()
        language = w.current_language
        self.pending = node.id
        self.refresh(node)
        self.message('')

        def work():
            try:
                result = provider.suggest_node_search_phrases(
                    node_title=node.title, note=note, imagination_level=imagination, language=language)
            except Exception as error:
                result = error
            self.finished.emit(node.id, note, result)

        w._start_background_task(work, name='node-search-phrases', on_rejected=lambda: self.receive(
            node.id, note, RuntimeError('当前无法启动后台任务。')))

    def is_editing(self):
        return (self.w.center_result_stack.currentWidget() is self.flow.cw.planning_scroll
                and self.w.creative_content_tabs.currentIndex() == 0)

    def receive(self, node_id, note, result):
        self.pending = None
        w = self.w
        if w._closing:
            return
        node = w._current_creative_node()
        self.refresh(node)
        if not node or node.id != node_id or not self.is_editing():
            return
        w._save_current_creative_node_editor_snapshot()
        node = w._current_creative_node()
        if not node or node.id != node_id or self.flow.planning_note(node) != note:
            self.message('正文已修改，请基于新正文重新生成建议。')
            return
        if isinstance(result, Exception):
            self.message(f'未能生成关键词：{result}')
            return
        self.offer(node, result, report_empty=True)

    def offer(self, node, suggestions, *, report_empty=False):
        # Reuse search phrases supplied with accepted writing suggestions.
        # Explicit AI suggestions use this same merge after their task returns.
        values, removed = self.values(node.id)
        additions = [value for value in clean_search_phrases(suggestions) if name_key(value) not in removed]
        merged = clean_search_phrases(values + additions)
        if merged == values:
            if report_empty:
                self.message('没有新的关键词建议。')
            return
        self.save(node, merged, removed)
        self.message('建议已加入。可以修改或移除，再用这些词找参考。')
