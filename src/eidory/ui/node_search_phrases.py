from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from eidory.core.creative_entries import name_key
from eidory.core.search_targets import (
    MAX_SEARCH_PHRASES, clean_search_phrases, node_phrase_state, search_phrase_fits_role, search_phrase_node_scope,
)
from eidory.ui.edit_history import undoable
from eidory.ui.wrapping_layout import WrappingLayout


class NodeSearchPhrases(QWidget):
    finished = Signal(int, str, object)

    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.pending = None
        self.rendered = None
        self.alternates = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        header = QHBoxLayout()
        header.addWidget(QLabel('找图关键词'), 1)
        self.suggest = QPushButton('AI 追加关键词')
        self.suggest.clicked.connect(lambda: self.request())
        self.suggest.setToolTip('保留已有关键词，补充新的视觉方向。')
        header.addWidget(self.suggest)
        self.regenerate = QPushButton('重新生成关键词')
        self.regenerate.clicked.connect(lambda: self.request(regenerate=True))
        self.regenerate.setToolTip('换一组 AI 关键词，保留总体词和手动加过或改过的词。')
        header.addWidget(self.regenerate)
        self.add = QPushButton('＋ 手动添加')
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
        self.alternate_hint = QLabel('备选新关键词')
        self.alternate_hint.setProperty('role', 'muted')
        layout.addWidget(self.alternate_hint)
        self.alternate_chips = QWidget()
        self.alternate_chips.setLayout(WrappingLayout())
        layout.addWidget(self.alternate_chips)
        self.alternate_hint.hide()
        self.alternate_chips.hide()
        search = QHBoxLayout()
        search.addStretch(1)
        search.addWidget(flow.document_search)
        layout.addLayout(search)
        self.finished.connect(self.receive)

    @property
    def w(self):
        return self.flow.w

    def values(self, node_id):
        node = self.w.store.get_creative_node(node_id)
        if not node:
            return [], frozenset()
        state = self.state(node)
        return state.queries, state.removed

    def state(self, node, note=None):
        if note is None:
            note = self.flow.planning_note(node)
        role, _ = self.role(node)
        return node_phrase_state(self.w.workflow_upgrade.state.options(node.id), note, fallback=node.title,
                                 role=role, base_query=node.search_query)

    def role(self, node):
        return search_phrase_node_scope(node.title, self.w._creative_node_path_text(node.id))

    def refresh(self, node):
        self.setVisible(bool(node))
        if not node:
            return
        if not self.rendered or self.rendered[0] != node.id:
            self.feedback.hide()
            self.show_alternates([])
        state = self.state(node)
        self.flow.document_search.setText(f'用这 {len(state.queries)} 个关键词找参考' if state.primary else '找参考')
        self.flow.document_search.setEnabled(bool(state.primary and self.w.search_button.isEnabled()))
        self.add.setEnabled(len(state.details) < MAX_SEARCH_PHRASES)
        self.suggest.setEnabled(self.pending is None)
        self.regenerate.setEnabled(self.pending is None)
        busy = self.pending and self.pending[0] == node.id
        self.suggest.setText('正在追加…' if busy and not self.pending[2] else 'AI 追加关键词')
        self.regenerate.setText('正在重新生成…' if busy and self.pending[2] else '重新生成关键词')
        if self.rendered == (node.id, state):
            return
        self.rendered = (node.id, state)
        self.hint.setText('总体词固定排第一，参与每次搜图。点词可改，点 × 移除其他词。' if state.primary
                          else '写下构思后会提取首条总体词，也可以点击「总体」手动填写。')
        if state.inactive:
            self.hint.setText(self.hint.text() + f' 有 {len(state.inactive)} 条旧 AI 词超出节点范围，已跳过。')
        chips = self.chips.layout()
        while chips.count():
            widget = chips.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        overview = QPushButton()
        overview.setText(overview.fontMetrics().elidedText(
            '总体 · ' + (state.primary or '待填写'), Qt.TextElideMode.ElideRight, 260))
        overview.setAccessibleName('总体关键词：' + (state.primary or '待填写'))
        overview.setToolTip('每次搜图都使用这个词。点击可修改。')
        overview.clicked.connect(lambda: self.edit(state.primary, primary=True))
        chips.addWidget(overview)
        for phrase in state.details:
            chip = QWidget()
            row = QHBoxLayout(chip)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(2)
            edit = QPushButton(phrase)
            caption = ('已跳过 · ' if phrase in state.inactive else '') + phrase
            edit.setText(edit.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, 240))
            edit.setAccessibleName(caption)
            edit.setToolTip(caption)
            edit.clicked.connect(lambda _, value=phrase: self.edit(value))
            row.addWidget(edit)
            remove = QPushButton('×')
            remove.setAccessibleName('移除关键词：' + phrase)
            remove.setToolTip(remove.accessibleName())
            remove.clicked.connect(lambda _, value=phrase: self.remove(value))
            row.addWidget(remove)
            chips.addWidget(chip)

    def message(self, text):
        self.feedback.setText(text)
        self.feedback.setVisible(bool(text))

    def show_alternates(self, phrases):
        self.alternates = list(phrases)
        layout = self.alternate_chips.layout()
        while layout.count():
            widget = layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        for phrase in phrases:
            chip = QPushButton()
            chip.setText(chip.fontMetrics().elidedText(phrase, Qt.TextElideMode.ElideRight, 240))
            chip.setAccessibleName('采用备选关键词：' + phrase)
            chip.setToolTip(phrase + '\n点击采用。找图词已满时，先选择要替换的词。')
            chip.clicked.connect(lambda _, value=phrase: self.use_alternate(value))
            layout.addWidget(chip)
        self.alternate_hint.setVisible(bool(phrases))
        self.alternate_chips.setVisible(bool(phrases))

    def use_alternate(self, phrase):
        node = self.w._current_creative_node()
        if not node or phrase not in self.alternates:
            return
        state = self.state(node)
        values, removed = list(state.details), set(state.removed)
        key = name_key(phrase)
        if key in {name_key(value) for value in state.queries} or key in removed:
            self.message('这条备选已在列表中，或已被移除。')
            self.show_alternates([value for value in self.alternates if value != phrase])
            return
        if len(values) == MAX_SEARCH_PHRASES:
            old, ok = QInputDialog.getItem(self.w, '替换找图关键词', f'用「{phrase}」替换哪一条？',
                                            values, len(values) - 1, False)
            if not ok or old not in values:
                return
            values[values.index(old)] = phrase
            removed.add(name_key(old))
        else:
            values.append(phrase)
        self.save(node, values, removed, manual=state.manual | {key})
        self.show_alternates([value for value in self.alternates if value != phrase])
        self.message('已采用这条关键词。')

    @undoable('修改找图关键词')
    def save(self, node, values, removed, *, primary=None, manual=None):
        state = self.state(node)
        detail_keys = {name_key(value) for value in values}
        fields = {'values': list(values), 'removed': sorted(removed),
                  'primary': state.fixed if primary is None else primary,
                  'manual': sorted((state.manual if manual is None else manual) & detail_keys)}
        if primary is not None:
            fields['primary_origin'] = 'manual'
        self.w.workflow_upgrade.state.update_search_targets(
            node.id, phrases=fields)
        self.flow.cw.invalidate_entry_search(node.id)
        self.flow.refresh()

    def edit(self, old=None, *, primary=False):
        node = self.w._current_creative_node()
        if not node:
            return
        title = '编辑总体关键词' if primary else '编辑找图关键词' if old else '添加找图关键词'
        text, ok = QInputDialog.getText(self.w, title,
                                         '描述一个可见的画面或细节', QLineEdit.EchoMode.Normal, old or '')
        clean = clean_search_phrases([text])
        if not ok or not clean:
            return
        state = self.state(node)
        values, removed = list(state.details), set(state.removed)
        phrase = clean[0]
        if phrase == old:
            return
        key = name_key(phrase)
        if primary:
            self.save(node, [value for value in values if name_key(value) != key], removed, primary=phrase)
            self.message('')
            return
        if any(name_key(value) == key for value in state.queries if value != old):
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
        self.save(node, values, removed, manual=state.manual | {key})
        self.message('')

    def remove(self, phrase):
        node = self.w._current_creative_node()
        if node:
            state = self.state(node)
            if name_key(phrase) == name_key(state.primary):
                return
            values, removed = list(state.details), set(state.removed)
            if phrase in values:
                values.remove(phrase)
                removed.add(name_key(phrase))
                self.save(node, values, removed)
                self.message('')

    def request(self, *, regenerate=False):
        w = self.w
        if self.pending is not None:
            return
        w.workflow_upgrade.flush()
        node = w._current_creative_node()
        if not node or not node.parent_id or not self.is_editing():
            return
        note = self.flow.planning_note(node)
        if not note:
            self.message('先写下构思，再让 AI 建议关键词。')
            return
        provider = w._make_llm_provider()
        imagination = w.creative_node_imagination_slider.value()
        language = w.current_language
        state = self.state(node, note)
        existing = [*state.queries, *self.alternates]
        node_path = w._creative_node_path_text(node.id)
        self.pending = (node.id, state, regenerate)
        self.refresh(node)
        self.message('')

        def work():
            try:
                result = provider.suggest_node_search_phrases(
                    node_title=node.title, node_path=node_path, note=note, imagination_level=imagination,
                    existing=existing, removed=state.removed, regenerate=regenerate, language=language)
            except Exception as error:
                result = error
            self.finished.emit(node.id, note, result)

        w._start_background_task(work, name='node-search-phrases', on_rejected=lambda: self.receive(
            node.id, note, RuntimeError('当前无法启动后台任务。')))

    def is_editing(self):
        return (self.w.center_result_stack.currentWidget() is self.flow.cw.planning_scroll
                and self.w.creative_content_tabs.currentIndex() == 0)

    def receive(self, node_id, note, result):
        pending, self.pending = self.pending, None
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
        if not pending or pending[:2] != (node.id, self.state(node)):
            self.message('关键词已修改，请重新生成建议。')
            return
        if isinstance(result, Exception):
            self.message(f'未能生成关键词：{result}')
            return
        if result:
            self.show_alternates([])
        self.offer(node, result, report_empty=True, regenerate=pending[2])

    def offer(self, node, suggestions, *, report_empty=False, regenerate=False):
        # Reuse search phrases supplied with accepted writing suggestions.
        # Explicit AI suggestions use this same merge after their task returns.
        state = self.state(node)
        blocked = {name_key(value) for value in (state.primary, *state.details)} | state.removed
        role, _ = self.role(node)
        additions = [value for value in clean_search_phrases(suggestions)
                     if name_key(value) not in blocked and search_phrase_fits_role(value, role)]
        if not additions:
            if report_empty:
                self.message('没有新的关键词建议。')
            return
        values = [value for value in state.details if not regenerate or name_key(value) in state.manual]
        room = MAX_SEARCH_PHRASES - len(values)
        if regenerate and len(additions) < min(2, room):
            self.show_alternates(additions)
            self.message('新方向不足以换一组，已保留原词。可选用下方备选，或调高联想后重试。')
            return
        if room:
            self.save(node, values + additions[:room], state.removed)
        if report_empty and additions[room:]:
            self.show_alternates(additions[room:])
            self.message('找图词已满。点一条备选，再选择要替换的词。')
        elif room and regenerate:
            self.message('已换一组 AI 关键词。总体词和手动修改的词已保留。')
        elif room:
            self.message('建议已加入。可以修改或移除，再用这些词找参考。')
