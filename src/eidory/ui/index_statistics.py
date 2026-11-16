"""Coalesce index status reads and publish only on the GUI thread."""
from weakref import ref

from PySide6.QtCore import QObject, QTimer, Signal

from eidory.core.ai_vision import (
    AI_VISION_ANALYSIS_CHARACTER, AI_VISION_ANALYSIS_SCENE,
    ai_vision_prompt_version,
)


class IndexStatistics(QObject):
    finished = Signal(object)
    EMBEDDING = 1
    VISION = 2
    HEALTH = 4
    VIRTUAL = 8

    def __init__(self, window):
        super().__init__(window)
        self._window = ref(window)
        self.pending = 0
        self.running = False
        self.epoch = 0
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._start)
        self.finished.connect(self._accept)

    def request(self, flags):
        w = self._window()
        if w._closing:
            return
        self.pending |= flags
        if not w._database_maintenance_active and not self.running and not self.timer.isActive():
            self.timer.start(0)

    def invalidate(self):
        self.epoch += 1

    def _options(self, w):
        provider = w.embedding_provider
        return ((provider.model_name, provider.model_revision, provider.dim),
                (w._ai_vision_provider_name(), w._ai_vision_model_name_for_stats()))

    def _start(self):
        w = self._window()
        if w._closing or w._database_maintenance_active or self.running or not self.pending:
            return
        flags, self.pending = self.pending, 0
        self.running = True
        epoch, options = self.epoch, self._options(w)
        store = w.store
        def read():
            try:
                data = self._read(store, flags, options)
            except Exception as exc:
                data = exc
            self.finished.emit((epoch, flags, options, data))
        if w._start_background_task(read, name='index-statistics') is False:
            self.running = False
            self.pending |= flags

    @classmethod
    def _read(cls, store, flags, options):
        embedding_options, vision_options = options
        data = {}
        if flags & (cls.EMBEDDING | cls.HEALTH):
            name, revision, dim = embedding_options
            data['embedding'] = store.embedding_stats(model_name=name, model_revision=revision, embedding_dim=dim)
        if flags & (cls.VISION | cls.HEALTH):
            provider, model = vision_options
            for kind in (AI_VISION_ANALYSIS_SCENE, AI_VISION_ANALYSIS_CHARACTER):
                kwargs = dict(provider_name=provider, model_name=model, analysis_type=kind,
                              prompt_version=ai_vision_prompt_version(kind))
                data[kind] = store.ai_vision_stats_snapshot(**kwargs)
        if flags & cls.HEALTH:
            data['thumbnail'] = store.thumbnail_stats()
            data['color'] = store.color_feature_stats()
        if flags & cls.VIRTUAL:
            data['virtual'] = store.virtual_image_filter_counts()
        return data

    def _accept(self, result):
        self.running = False
        w = self._window()
        if w._closing:
            return
        epoch, flags, options, data = result
        if epoch != self.epoch or w._database_maintenance_active or options != self._options(w):
            self.request(flags)
        elif isinstance(data, Exception):
            w._record_error(f'索引状态读取失败：{data}')
            if flags & self.HEALTH:
                w.index_health_label.setText(f'索引健康读取失败：{data}')
        else:
            w._apply_index_statistics(flags, data)
        if self.pending:
            self.request(0)
