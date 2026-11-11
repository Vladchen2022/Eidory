"""Create editable node drafts for a new creative project."""


class InitialCreativeDrafts:
    def __init__(self, flow):
        self.flow = flow

    def is_busy(self):
        w = self.flow.w
        control = getattr(w, 'task_control', None)
        return bool((control and control.current) or w._creative_all_nodes_in_progress
                    or w._creative_node_note_in_progress)

    def start(self, project_id, node_ids=None):
        w, cw = self.flow.w, self.flow.cw
        if self.is_busy():
            w.statusBar().showMessage('请等待当前 AI 构思任务结束。')
            return
        w.workflow_upgrade.flush()
        project = w.store.get_creative_project(project_id)
        if not project:
            return
        nodes = w.store.list_creative_nodes(project_id)
        snapshots = [node for node in nodes if (node_ids is None or node.id in node_ids)
                     and cw.store.can_install_initial_draft(
                         node, cw.store.node(node.id), w.workflow_upgrade.state.options(node.id))]
        if not snapshots:
            w.statusBar().showMessage('没有可以起草的空节点。')
            return
        requests = [{'id': node.id, 'title': node.title, 'instruction': node.note,
                     'path': w._creative_node_path_text_from_nodes(node.id, nodes),
                     'format': cw.content_format(node)} for node in snapshots]
        context = cw.ai_context(project)
        language = w.current_language
        provider = w._make_llm_provider()
        task = w.task_control.begin('AI 起草项目节点', lambda: self.start(project_id, {node.id for node in snapshots}))
        w.task_control.bind(task, provider)
        w._set_creative_all_nodes_busy(True, '正在生成各节点的构思和关键词…')

        def run():
            drafts = {}
            error = ''
            for offset in range(0, len(requests), 4):
                chunk = requests[offset:offset + 4]
                task.emit('creative_all_node_notes_progress', (project_id, offset, len(requests), '起草项目节点'))
                for _ in range(2):
                    if task.cancelled.is_set():
                        return
                    try:
                        previous = [{'title': row['title'], 'note': drafts[row['id']]['note'][:250]}
                                    for row in requests if row['id'] in drafts][-12:]
                        drafts.update(provider.generate_initial_creative_drafts(
                            project_brief=context[0], project_extra=context[1], nodes=chunk,
                            previous=previous, language=language))
                    except Exception as exc:
                        error = str(exc)
                        break
                    chunk = [row for row in chunk if row['id'] not in drafts]
                    if not chunk:
                        break
                if error:
                    break
            if drafts:
                task.emit('initial_creative_drafts_done', (project_id, context, snapshots, drafts, error))
            else:
                task.emit('initial_creative_drafts_error', error or 'AI 没有返回可用的初稿。')

        w._start_background_task(run, name='initial-creative-drafts', on_rejected=lambda: task.emit(
            'initial_creative_drafts_error', '当前无法启动后台任务。'))

    def apply(self, project_id, context, snapshots, drafts, error):
        w, cw = self.flow.w, self.flow.cw
        w.workflow_upgrade.flush()
        project = w.store.get_creative_project(project_id)
        if not project or cw.ai_context(project) != context:
            w._set_creative_all_nodes_busy(False)
            w.statusBar().showMessage('项目已删除或主题已修改，未写入这次初稿。')
            return
        saved = []
        for node in snapshots:
            if node.id in drafts and cw.store.install_initial_draft(node, **drafts[node.id]):
                saved.append(node.id)
                cw.search_states.pop(node.id, None)
                w._creative_node_editor_drafts.pop(node.id, None)
                item = w._find_creative_node_tree_item(node.id)
                if item is not None:
                    w._apply_creative_node_note_marker(item, w.store.get_creative_node(node.id))
        w._set_creative_all_nodes_busy(False)
        if w.current_creative_project_id == project_id:
            if w.current_creative_node_id in saved:
                cw.reload_node(w.current_creative_node_id)
            self.flow.refresh()
        message = f'已起草 {len(saved)} / {len(snapshots)} 个节点，含找图关键词。'
        if len(drafts) > len(saved):
            message += ' 已修改的节点保留原内容。'
        if len(drafts) < len(snapshots):
            message += f' {len(snapshots) - len(drafts)} 个节点未生成。'
        if error:
            message += ' ' + error
        w.statusBar().showMessage(message)

    def failed(self, error):
        w = self.flow.w
        w._set_creative_all_nodes_busy(False)
        w.statusBar().showMessage(f'未能生成项目初稿：{error}')
