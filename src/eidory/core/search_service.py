from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from eidory.core.color_features import encode_image_color, encode_query_color
from eidory.core.duplicate_detection import reference_duplicate_scores
from eidory.core.embedding_provider import EmbeddingProvider
from eidory.core.image_loader import MAX_DECODED_IMAGE_PIXELS
from eidory.core.media_types import SUPPORTED_IMAGE_EXTENSIONS
from eidory.core.metadata_store import MetadataStore
from eidory.core.vector_index import VectorIndex
from eidory.core.visual_similarity import visual_signature, visual_similarity_score
from eidory.models import ImageItem


@dataclass(frozen=True)
class SemanticSearchResult:
    images: list[ImageItem]
    searchable_count: int
    candidate_limit: int


@dataclass(frozen=True)
class ColorSearchResult:
    images: list[ImageItem]
    searchable_count: int
    indexed_count: int
    candidate_limit: int


def adaptive_candidate_limit(searchable_count: int) -> int:
    return max(0, int(searchable_count))


class SearchService:
    _COLOR_FEATURE_WRITE_BATCH_SIZE = 64
    _SIMILAR_SHORTLIST_SIZE = 400
    _MIN_IMAGE_COSINE = .65
    _MIN_VISUAL_SIMILARITY = .60

    def __init__(
        self,
        *,
        store: MetadataStore,
        embedding_provider: EmbeddingProvider,
        vector_index: VectorIndex,
    ):
        self.store = store
        self.embedding_provider = embedding_provider
        self.vector_index = vector_index
        self._color_generation_lock = threading.Lock()
        self._color_generation_queue: OrderedDict[int, ImageItem] = OrderedDict()
        self._color_generation_running = False
        self._color_generation_worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._query_lock = threading.Lock()
        self._query_vectors: OrderedDict[tuple, np.ndarray] = OrderedDict()

    def _encode_query(self, query: str) -> np.ndarray:
        provider = self.embedding_provider
        key = (id(provider), provider.model_name, provider.model_revision, provider.dim, query)
        # Providers already serialize model inference. Coalesce duplicate requests
        # and retain only a small, model-specific text cache (never image results).
        with self._query_lock:
            vector = self._query_vectors.get(key)
            if vector is None:
                vector = np.asarray(provider.encode_text(query), dtype=np.float32).copy()
                self._query_vectors[key] = vector
                while len(self._query_vectors) > 128:
                    self._query_vectors.popitem(last=False)
            else:
                self._query_vectors.move_to_end(key)
            return vector.copy()

    def stop(self) -> None:
        self._stop_event.set()
        with self._color_generation_lock:
            self._color_generation_queue.clear()

    def background_running(self) -> bool:
        worker = self._color_generation_worker
        return worker is not None and worker.is_alive()

    def keyword_search(
        self,
        query: str,
        *,
        limit: int = 500,
        excluded_folder_path_prefixes: Sequence[str] | None = None,
        excluded_collection_ids: Sequence[int] | None = None,
    ) -> list[ImageItem]:
        return self.store.list_images(
            text_query=query,
            limit=limit,
            excluded_folder_path_prefixes=excluded_folder_path_prefixes,
            excluded_collection_ids=excluded_collection_ids,
        )

    def semantic_search(
        self,
        query: str,
        *,
        folder_id: int | None = None,
        folder_path_prefix: str | None = None,
        collection_id: int | None = None,
        tag_id: int | None = None,
        tag_ids: list[int] | None = None,
        tag_match_mode: str = "any",
        status_filter: str | None = None,
        virtual_filter: str | None = None,
        allowed_image_ids: set[int] | None = None,
        orientation: str | None = None,
        limit: int | None = None,
        excluded_folder_path_prefixes: Sequence[str] | None = None,
        excluded_collection_ids: Sequence[int] | None = None,
    ) -> SemanticSearchResult:
        if not query.strip():
            images = self.store.list_images(
                folder_id=folder_id,
                folder_path_prefix=folder_path_prefix,
                collection_id=collection_id,
                tag_id=tag_id,
                tag_ids=tag_ids,
                tag_match_mode=tag_match_mode,
                status_filter=status_filter,
                virtual_filter=virtual_filter,
                excluded_folder_path_prefixes=excluded_folder_path_prefixes,
                excluded_collection_ids=excluded_collection_ids,
                limit=limit if allowed_image_ids is None else None,
            )
            if allowed_image_ids is not None:
                images = [image for image in images if image.id in allowed_image_ids]
                if limit is not None:
                    images = images[:limit]
            return SemanticSearchResult(
                images=images,
                searchable_count=len(images),
                candidate_limit=len(images),
            )

        candidate_ids = self.store.searchable_image_ids_for_model(
            model_name=self.embedding_provider.model_name,
            model_revision=self.embedding_provider.model_revision,
            embedding_dim=self.embedding_provider.dim,
            folder_id=folder_id,
            folder_path_prefix=folder_path_prefix,
            collection_id=collection_id,
            tag_id=tag_id,
            tag_ids=tag_ids,
            tag_match_mode=tag_match_mode,
            status_filter=status_filter,
            virtual_filter=virtual_filter,
            orientation=orientation,
            excluded_folder_path_prefixes=excluded_folder_path_prefixes,
            excluded_collection_ids=excluded_collection_ids,
        )
        if allowed_image_ids is not None:
            candidate_ids = [image_id for image_id in candidate_ids if image_id in allowed_image_ids]
        candidate_limit = adaptive_candidate_limit(len(candidate_ids))
        if limit is not None:
            candidate_limit = min(candidate_limit, limit)
        if candidate_limit == 0:
            return SemanticSearchResult(
                images=[],
                searchable_count=len(candidate_ids),
                candidate_limit=0,
            )

        query_vector = self._encode_query(query)
        matches = self.vector_index.search(
            query_vector,
            candidate_limit,
            allowed_image_ids=set(candidate_ids),
        )
        image_ids = [image_id for image_id, _score in matches]
        scores = {image_id: score for image_id, score in matches}
        return SemanticSearchResult(
            images=self.store.images_by_ids(image_ids, scores),
            searchable_count=len(candidate_ids),
            candidate_limit=candidate_limit,
        )

    def similar_image_search(
        self,
        image_id: int,
        *,
        folder_id: int | None = None,
        folder_path_prefix: str | None = None,
        collection_id: int | None = None,
        tag_id: int | None = None,
        tag_ids: list[int] | None = None,
        tag_match_mode: str = "any",
        status_filter: str | None = None,
        virtual_filter: str | None = None,
        allowed_image_ids: set[int] | None = None,
        excluded_folder_path_prefixes: Sequence[str] | None = None,
        excluded_collection_ids: Sequence[int] | None = None,
        limit: int | None = None,
        orientation: str | None = None,
    ) -> SemanticSearchResult:
        reference = self.store.get_image(image_id)
        if reference is None or reference.is_missing or reference.file_ext not in SUPPORTED_IMAGE_EXTENSIONS:
            return SemanticSearchResult(images=[], searchable_count=0, candidate_limit=0)

        scope = dict(
            folder_id=folder_id,
            folder_path_prefix=folder_path_prefix,
            collection_id=collection_id,
            tag_id=tag_id,
            tag_ids=tag_ids,
            tag_match_mode=tag_match_mode,
            status_filter=status_filter,
            virtual_filter=virtual_filter,
            excluded_folder_path_prefixes=excluded_folder_path_prefixes,
            excluded_collection_ids=excluded_collection_ids,
        )
        candidates = {
            image.id: image for image in self.store.list_images(limit=None, **scope)
            if image.id != image_id and image.file_ext in SUPPORTED_IMAGE_EXTENSIONS and not image.is_missing
            and (allowed_image_ids is None or image.id in allowed_image_ids)
        }
        if orientation is not None:
            candidates = {
                iid: image for iid, image in candidates.items()
                if image.width and image.height and (
                    "landscape" if image.width / image.height > 1.08 else
                    "portrait" if image.width / image.height < .92 else "square"
                ) == orientation
            }
        searchable_count = len(candidates)
        if not candidates or (limit is not None and limit <= 0):
            return SemanticSearchResult(images=[], searchable_count=searchable_count, candidate_limit=0)

        scores = reference_duplicate_scores(
            reference, candidates.values(), self.store.image_hash_records([image_id, *candidates]),
            cancelled=self._stop_event.is_set,
        )
        query_vector = self.image_embedding(image_id)
        candidate_limit = len(scores)
        vector_candidates = []
        if query_vector is not None and not self._stop_event.is_set():
            remaining = candidates.keys() - scores.keys()
            shortlist_size = min(len(remaining), self._SIMILAR_SHORTLIST_SIZE)
            candidate_limit += shortlist_size
            matches = self.vector_index.search(query_vector, shortlist_size, allowed_image_ids=remaining)
            vector_candidates = [matched_id for matched_id, _ in matches]
            signature = visual_signature(reference, source_pixel_limit=MAX_DECODED_IMAGE_PIXELS) if matches else None
            for matched_id, cosine in matches:
                if cosine < self._MIN_IMAGE_COSINE or self._stop_event.is_set():
                    break
                if signature is not None:
                    similarity = visual_similarity_score(reference, signature, candidates[matched_id], cosine)
                    if similarity >= self._MIN_VISUAL_SIMILARITY:
                        scores[matched_id] = min(.93, similarity)
                elif cosine >= .78:
                    scores[matched_id] = min(.93, cosine)
        from eidory.core.visual_research import source_matches
        if not self._stop_event.is_set():
            pending = {iid: item for iid, item in candidates.items() if scores.get(iid,0)<.94}
            if pending:
                try:
                    verified = source_matches(
                        self.store, reference, pending, self._stop_event.is_set, vector_candidates
                    )
                    scores.update(verified)
                    candidate_limit = max(candidate_limit, len(scores))
                except (OSError, ValueError):
                    pass
        ordered_ids = sorted(scores, key=lambda iid: (-scores[iid], iid))
        return SemanticSearchResult(
            images=[replace(candidates[iid], score=scores[iid]) for iid in ordered_ids[:limit]],
            searchable_count=searchable_count,
            candidate_limit=candidate_limit,
        )

    def image_embedding(self, image_id: int) -> np.ndarray | None:
        return self.store.embedding_vector_for_image(
            image_id,
            model_name=self.embedding_provider.model_name,
            model_revision=self.embedding_provider.model_revision,
            embedding_dim=self.embedding_provider.dim,
        )

    def color_search(
        self,
        rgb: tuple[int, int, int],
        *,
        folder_id: int | None = None,
        folder_path_prefix: str | None = None,
        collection_id: int | None = None,
        tag_id: int | None = None,
        tag_ids: list[int] | None = None,
        tag_match_mode: str = "any",
        status_filter: str | None = None,
        virtual_filter: str | None = None,
        allowed_image_ids: set[int] | None = None,
        limit: int | None = None,
        generate_missing_features: bool = True,
        excluded_folder_path_prefixes: Sequence[str] | None = None,
        excluded_collection_ids: Sequence[int] | None = None,
    ) -> ColorSearchResult:
        candidates = self.store.color_search_candidates(
            folder_id=folder_id,
            folder_path_prefix=folder_path_prefix,
            collection_id=collection_id,
            tag_id=tag_id,
            tag_ids=tag_ids,
            tag_match_mode=tag_match_mode,
            status_filter=status_filter,
            virtual_filter=virtual_filter,
            excluded_folder_path_prefixes=excluded_folder_path_prefixes,
            excluded_collection_ids=excluded_collection_ids,
        )
        if allowed_image_ids is not None:
            candidates = [image for image in candidates if image.id in allowed_image_ids]
        if not candidates:
            return ColorSearchResult(images=[], searchable_count=0, indexed_count=0, candidate_limit=0)

        candidate_ids = [image.id for image in candidates]
        missing_ids = self.store.color_feature_ids_needing_generation(candidate_ids)
        if missing_ids and generate_missing_features:
            self._ensure_color_features([image for image in candidates if image.id in missing_ids])
        features = self.store.color_features_by_image_ids(candidate_ids)
        if missing_ids and not generate_missing_features:
            self._queue_color_feature_generation(
                [image for image in candidates if image.id in missing_ids]
            )
        if not features:
            return ColorSearchResult(
                images=[],
                searchable_count=len(candidates),
                indexed_count=0,
                candidate_limit=0,
            )

        query_vector = encode_query_color(rgb)
        feature_ids = [image_id for image_id in candidate_ids if image_id in features]
        if not feature_ids:
            return ColorSearchResult(
                images=[],
                searchable_count=len(candidates),
                indexed_count=len(features),
                candidate_limit=0,
            )
        matrix = np.vstack([features[image_id] for image_id in feature_ids]).astype(np.float32, copy=False)
        scores_array = matrix @ query_vector
        positive_indexes = np.flatnonzero(scores_array > 0)
        if positive_indexes.shape[0] == 0:
            scored: list[tuple[int, float]] = []
        else:
            ordered_indexes = positive_indexes[np.argsort(-scores_array[positive_indexes])]
            scored = [
                (feature_ids[int(index)], float(scores_array[int(index)]))
                for index in ordered_indexes
            ]
        limited = scored if limit is None else scored[: max(0, int(limit))]
        image_ids = [image_id for image_id, _score in limited]
        scores = {image_id: score for image_id, score in limited}
        return ColorSearchResult(
            images=self.store.images_by_ids(image_ids, scores),
            searchable_count=len(candidates),
            indexed_count=len(features),
            candidate_limit=len(limited),
        )

    def _queue_color_feature_generation(self, images: list[ImageItem]) -> None:
        queued = False
        with self._color_generation_lock:
            if self._stop_event.is_set():
                return
            for image in images:
                if image.id in self._color_generation_queue:
                    continue
                self._color_generation_queue[image.id] = image
                queued = True
            if not queued or self._color_generation_running:
                return
            self._color_generation_running = True
        worker = threading.Thread(
            target=self._run_color_feature_generation,
            name="EidoryColorFeatureWorker",
            daemon=True,
        )
        self._color_generation_worker = worker
        worker.start()

    def _run_color_feature_generation(self) -> None:
        while True:
            batch: list[ImageItem] = []
            with self._color_generation_lock:
                while self._color_generation_queue and len(batch) < self._COLOR_FEATURE_WRITE_BATCH_SIZE:
                    _image_id, image = self._color_generation_queue.popitem(last=False)
                    batch.append(image)
                if not batch:
                    self._color_generation_running = False
                    return
            try:
                self._ensure_color_features(batch)
            except Exception:
                continue

    def _ensure_color_features(self, images: list[ImageItem]) -> None:
        image_ids = [image.id for image in images]
        ready_ids = set(self.store.color_features_by_image_ids(image_ids))
        failed_ids = self.store.color_feature_ids_by_status(image_ids, ["failed"])
        success_records: list[tuple[int, np.ndarray]] = []
        failure_records: list[tuple[int, str]] = []

        def flush() -> None:
            nonlocal success_records, failure_records
            if success_records:
                self.store.upsert_color_feature_successes(success_records)
                success_records = []
            if failure_records:
                self.store.mark_color_features_failed(failure_records)
                failure_records = []

        for image in images:
            if self._stop_event.is_set():
                break
            if image.id in ready_ids or image.id in failed_ids:
                continue
            path = Path(image.file_path)
            if image.is_missing or not path.exists():
                continue
            try:
                success_records.append((image.id, encode_image_color(image.file_path)))
            except Exception as exc:
                failure_records.append((image.id, str(exc)))
            if len(success_records) + len(failure_records) >= self._COLOR_FEATURE_WRITE_BATCH_SIZE:
                flush()
        flush()
