"""Serialize durable board layout writes without holding up navigation."""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition


class BoardLayoutWriter:
    def __init__(self, store):
        self._store = store
        self._condition = Condition()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Eidory-board-save")
        self._pending = {}
        self._latest = {}
        self._errors = {}
        self._running = False

    def submit(self, key, payload):
        with self._condition:
            # Each entry has its own identity, even for an identical layout.
            entry = (object(), payload)
            self._latest[key] = self._pending[key] = entry
            self._errors.pop(key, None)
            self._start_locked()

    def _start_locked(self):
        if not self._running and self._pending:
            self._running = True
            self._pool.submit(self._drain)

    def _drain(self):
        while True:
            with self._condition:
                if not self._pending:
                    self._running = False
                    self._condition.notify_all()
                    return
                key = next(iter(self._pending))
                entry = self._pending.pop(key)
            kind, identifier = key
            try:
                save = (self._store.save_creative_node_board_layout if kind == 'node'
                        else self._store.save_temporary_project_board_layout)
                save(identifier, entry[1])
            except Exception as exc:
                with self._condition:
                    if self._latest.get(key) is entry:
                        self._errors[key] = str(exc)
            else:
                with self._condition:
                    if self._latest.get(key) is entry:
                        del self._latest[key]

    def latest(self, key):
        with self._condition:
            entry = self._latest.get(key)
            return entry[1] if entry else None

    def status(self):
        with self._condition:
            return self._running, next(iter(self._errors.values()), None)

    def retry_failed(self):
        with self._condition:
            for key in self._errors:
                self._pending[key] = self._latest[key]
            self._errors.clear()
            self._start_locked()

    def flush(self):
        """Barrier for backups, exports and version operations that read disk."""
        self.retry_failed()
        with self._condition:
            if not self._condition.wait_for(lambda: not self._running, timeout=35):
                raise TimeoutError("等待看板保存超时")
            if self._errors:
                raise OSError(next(iter(self._errors.values())))

    def shutdown(self):
        self._pool.shutdown(wait=False)
