from __future__ import annotations

import threading

import numpy as np

from eidory.core.metadata_store import MetadataStore


class VectorIndex:
    def __init__(
        self,
        store: MetadataStore,
        *,
        model_name: str,
        model_revision: str,
        embedding_dim: int,
    ):
        self.store = store
        self.model_name = model_name
        self.model_revision = model_revision
        self.embedding_dim = embedding_dim
        self._image_ids = np.empty((0,), dtype=np.int64)
        self._matrix = np.empty((0, embedding_dim), dtype=np.float32)
        self._id_to_index: dict[int, int] = {}
        self._dirty = True
        self._lock = threading.RLock()
        self._updates: dict[int, np.ndarray] = {}
        self._removed: set[int] = set()

    def invalidate(self) -> None:
        with self._lock:
            self._dirty = True

    def reload(self) -> None:
        # Serialize publication with upsert/invalidate. An indexer may commit
        # during the DB read; its following upsert must not be lost on publish.
        with self._lock:
            image_ids, matrix = self.store.embeddings_for_model(
                model_name=self.model_name,
                model_revision=self.model_revision,
                embedding_dim=self.embedding_dim,
            )
            matrix = _normalize_matrix(matrix)
            matrix.flags.writeable = False
            self._image_ids = image_ids
            self._matrix = matrix
            self._id_to_index = {
                int(image_id): index
                for index, image_id in enumerate(image_ids)
            }
            self._updates.clear()
            self._removed.clear()
            self._dirty = False

    def upsert(self, image_id: int, vector: np.ndarray) -> None:
        normalized = _normalize_vector(vector, self.embedding_dim)
        if normalized is None:
            raise ValueError("embedding vector must be finite and nonzero")
        with self._lock:
            if self._dirty:
                return
            self._updates[int(image_id)] = normalized
            self._removed.discard(int(image_id))
            if len(self._updates) + len(self._removed) >= 256:
                self._compact_updates()

    def remove(self, image_id: int) -> None:
        with self._lock:
            self._updates.pop(int(image_id), None)
            self._removed.add(int(image_id))
            if len(self._updates) + len(self._removed) >= 256:
                self._compact_updates()

    def _compact_updates(self) -> None:
        """Publish a new immutable snapshot without rereading the database."""
        if not self._updates and not self._removed:
            return
        keep = np.ones(len(self._image_ids), dtype=bool)
        removed_rows = [self._id_to_index[i] for i in self._removed
                        if i in self._id_to_index]
        keep[removed_rows] = False
        ids = self._image_ids[keep]
        new_ids = [i for i in self._updates if i not in self._id_to_index]
        if new_ids:
            ids = np.concatenate((ids, np.asarray(new_ids, dtype=np.int64)))
        matrix = np.empty((len(ids), self.embedding_dim), dtype=np.float32)
        base_count = int(np.count_nonzero(keep))
        matrix[:base_count] = self._matrix[keep] if removed_rows else self._matrix
        id_to_index = {int(image_id): row for row, image_id in enumerate(ids)}
        if self._updates:
            update_ids = list(self._updates)
            rows = [id_to_index[i] for i in update_ids]
            matrix[rows] = np.stack([self._updates[i] for i in update_ids])
        if len(ids) > 1 and np.any(ids[1:] < ids[:-1]):
            order = np.argsort(ids)
            ids = ids[order]
            matrix = matrix[order]
            id_to_index = {int(image_id): row for row, image_id in enumerate(ids)}
        matrix.flags.writeable = False
        self._image_ids = ids
        self._matrix = matrix
        self._id_to_index = id_to_index
        self._updates.clear()
        self._removed.clear()

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        allowed_image_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if top_k <= 0 or (allowed_image_ids is not None and not allowed_image_ids):
            return []
        query = _normalize_vector(query_vector, self.embedding_dim)
        if query is None:
            return []

        with self._lock:
            if self._dirty:
                self.reload()
            image_ids = self._image_ids
            matrix = self._matrix
            id_to_index = self._id_to_index
            updates = dict(self._updates)
            removed = set(self._removed)

        if allowed_image_ids is None:
            # The published arrays are immutable. Score them directly instead
            # of rebuilding a Python ID list and gathering every score again.
            candidate_ids = image_ids
            candidate_scores = matrix @ query
            if updates:
                update_ids = list(updates)
                update_scores = np.stack([updates[i] for i in update_ids]) @ query
                new_ids = []
                new_scores = []
                for image_id, score in zip(update_ids, update_scores):
                    row = id_to_index.get(image_id)
                    if row is None:
                        new_ids.append(image_id)
                        new_scores.append(score)
                    else:
                        candidate_scores[row] = score
                if new_ids:
                    candidate_ids = np.concatenate((image_ids, np.asarray(new_ids, dtype=np.int64)))
                    candidate_scores = np.concatenate((candidate_scores, np.asarray(new_scores, dtype=np.float32)))
            if removed:
                keep = np.ones(len(candidate_ids), dtype=bool)
                removed_rows = [id_to_index[i] for i in removed if i in id_to_index]
                keep[removed_rows] = False
                candidate_ids = candidate_ids[keep]
                candidate_scores = candidate_scores[keep]
            if updates and len(candidate_ids) > 1 and np.any(candidate_ids[1:] < candidate_ids[:-1]):
                order = np.argsort(candidate_ids)
                candidate_ids = candidate_ids[order]
                candidate_scores = candidate_scores[order]
        else:
            candidate_ids = [int(i) for i in allowed_image_ids
                             if i not in removed and (i in id_to_index or i in updates)]
            indexes = np.asarray([id_to_index.get(i, -1) for i in candidate_ids], dtype=np.int64)
            in_base = indexes >= 0
            candidate_scores = np.empty(len(candidate_ids), dtype=np.float32)
            # Small node/folder scopes need not multiply the entire library matrix.
            if len(candidate_ids) < matrix.shape[0] // 4:
                candidate_scores[in_base] = matrix[indexes[in_base]] @ query
            else:
                scores = matrix @ query
                candidate_scores[in_base] = scores[indexes[in_base]]
            if updates:
                positions = [j for j, i in enumerate(candidate_ids) if i in updates]
                if positions:
                    candidate_scores[positions] = np.vstack([updates[candidate_ids[j]] for j in positions]) @ query
        if len(candidate_ids) == 0:
            return []

        k = min(top_k, len(candidate_ids))
        if k == candidate_scores.shape[0]:
            order = np.argsort(-candidate_scores)
        else:
            local_candidates = np.argpartition(-candidate_scores, k - 1)[:k]
            order = local_candidates[np.argsort(-candidate_scores[local_candidates])]
        return [
            (int(candidate_ids[index]), float(candidate_scores[index]))
            for index in order
        ]


def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix.astype(np.float32, copy=False)
    if not matrix.flags.writeable:
        matrix = matrix.copy()
    for start in range(0, len(matrix), 2048):
        block = matrix[start:start + 2048]
        with np.errstate(over="ignore", under="ignore"):
            norms = np.linalg.norm(block, axis=1, keepdims=True)
        unusual = (norms[:, 0] == 0) | ~np.isfinite(norms[:, 0])
        if unusual.any():
            wide = block[unusual].astype(np.float64)
            wide_norms = np.linalg.norm(wide, axis=1, keepdims=True)
            wide_norms[wide_norms == 0] = 1
            block[unusual] = wide / wide_norms
            norms[unusual] = 1
        block /= norms
    return matrix


def _normalize_vector(vector: np.ndarray, embedding_dim: int) -> np.ndarray | None:
    with np.errstate(over="ignore", under="ignore"):
        query = np.asarray(vector, dtype=np.float32)
    if query.ndim != 1:
        raise ValueError("embedding vector must be one-dimensional")
    if query.shape[0] != embedding_dim:
        raise ValueError(
            f"embedding vector dim {query.shape[0]} does not match index dim {embedding_dim}"
        )
    wide = query.astype(np.float64)
    norm = np.linalg.norm(wide)
    if not np.isfinite(norm) or norm == 0:
        return None
    return (wide / norm).astype(np.float32)
