from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest

from eidory.core.vector_index import VectorIndex


class _Store:
    def __init__(self, ids, vectors):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.vectors = np.asarray(vectors, dtype=np.float32).reshape((-1, 2))
        self.calls = 0

    def embeddings_for_model(self, **kwargs):
        self.calls += 1
        return self.ids.copy(), self.vectors.copy()


def _index(ids=(), vectors=()):
    store = _Store(ids, vectors)
    index = VectorIndex(store, model_name="test", model_revision="1", embedding_dim=2)
    index.reload()
    return index, store


def _compact(index):
    with index._lock:
        index._compact_updates()


def test_empty_base_overlay_only_and_empty_scope():
    index, store = _index()
    assert index.search([1, 0], 10) == []
    index.upsert(8, [0, 1])
    index.upsert(3, [1, 0])
    assert index.search([1, 0], 10) == [(3, 1.0), (8, 0.0)]
    assert index.search([1, 0], 10, set()) == []
    assert index.search([1, 0], 10, {8, 999}) == [(8, 0.0)]
    _compact(index)
    assert index.search([1, 0], 10) == [(3, 1.0), (8, 0.0)]
    assert not index._matrix.flags.writeable
    assert store.calls == 1


def test_extreme_and_nonfinite_vectors():
    index, _ = _index([1, 2], [[1e38, 0], [0, 1e-35]])
    assert index.search([1e38, 0], 2) == [(1, 1.0), (2, 0.0)]
    assert index.search([0, 1e-35], 2) == [(2, 1.0), (1, 0.0)]
    assert index.search([np.inf, 1], 2) == []
    assert index.search([np.nan, 1], 2) == []
    with pytest.raises(ValueError, match="finite and nonzero"):
        index.upsert(1, [np.nan, 1])
    assert index.search([1, 0], 1) == [(1, 1.0)]


def test_remove_unknown_all_and_reinsert_across_compaction():
    index, store = _index([1, 2], [[1, 0], [0, 1]])
    index.remove(999)
    index.remove(1)
    index.upsert(1, [-1, 0])
    assert index.search([1, 0], 10) == [(2, 0.0), (1, -1.0)]
    index.remove(1)
    index.remove(2)
    _compact(index)
    assert index.search([1, 0], 10) == []
    index.upsert(2, [1, 0])
    assert index.search([1, 0], 10) == [(2, 1.0)]
    _compact(index)
    assert index.search([1, 0], 10, {2}) == [(2, 1.0)]
    assert store.calls == 1


def test_compaction_handles_unsorted_base_updates_and_new_ids():
    index, _ = _index([8, 2, 5], [[1, 0], [0, 1], [-1, 0]])
    index.upsert(8, [0.8, 0.6])
    index.remove(2)
    index.upsert(1, [1, 0])
    before = index.search([1, 0], 10)
    _compact(index)
    assert index._image_ids.tolist() == [1, 5, 8]
    assert index._id_to_index == {1: 0, 5: 1, 8: 2}
    assert index.search([1, 0], 10) == before
    assert index.search([1, 0], 10, {5, 8}) == [(8, float(np.float32(0.8))), (5, -1.0)]


def test_search_keeps_consistent_snapshot_during_compaction():
    index, store = _index([1, 2, 3], [[1, 0], [0.8, 0.6], [0, 1]])
    index.upsert(4, [-0.6, 0.8])
    started, release = threading.Event(), threading.Event()

    class _BlockingMatrix(np.ndarray):
        def __matmul__(self, other):
            started.set()
            assert release.wait(5), "search did not resume"
            return np.asarray(self) @ other

    old_matrix = index._matrix.view(_BlockingMatrix)
    index._matrix = old_matrix
    old_values = np.asarray(old_matrix).copy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(index.search, np.array([1, 0], dtype=np.float32), 10)
        try:
            assert started.wait(5), "search did not reach snapshot scoring"
            index.remove(1)
            index.upsert(2, [-0.8, 0.6])
            index.remove(4)
            index.upsert(5, [-1, 0])
            _compact(index)
        finally:
            release.set()
        result = future.result(timeout=5)
    assert [item[0] for item in result] == [1, 2, 3, 4]
    np.testing.assert_allclose([item[1] for item in result], [1, 0.8, 0, -0.6])
    assert [item[0] for item in index.search([1, 0], 10)] == [3, 2, 5]
    np.testing.assert_array_equal(old_matrix, old_values)
    assert not old_matrix.flags.writeable
    assert not index._matrix.flags.writeable
    assert store.calls == 1
