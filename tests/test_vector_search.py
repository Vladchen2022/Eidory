from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from eidory.core.duplicate_detection import build_image_hash_cache_record
from eidory.core.embedding_provider import EmbeddingProvider
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_service import SearchService, adaptive_candidate_limit
from eidory.core.vector_index import VectorIndex


class FakeEmbeddingProvider(EmbeddingProvider):
    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def model_revision(self) -> str:
        return "test"

    @property
    def dim(self) -> int:
        return 2

    def encode_image(self, image_path: str) -> np.ndarray:
        raise NotImplementedError

    def encode_text(self, text: str) -> np.ndarray:
        if "blue" in text:
            return np.asarray([0.0, 1.0], dtype=np.float32)
        return np.asarray([1.0, 0.0], dtype=np.float32)


class VectorSearchTest(unittest.TestCase):
    def test_numpy_vector_index_orders_by_cosine_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MetadataStore(Path(tmp) / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(Path(tmp) / "library"))
            other_folder_id = store.add_folder(str(Path(tmp) / "other"))
            red_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "red.jpg", 1)
            blue_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "blue.jpg", 2)
            other_id = self._insert_image(store, other_folder_id, Path(tmp) / "other" / "other.jpg", 3)
            video_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "clip.mp4", 4)
            excluded_collection_id = store.create_collection("排除分类")
            store.assign_images_to_collection([red_id, blue_id], excluded_collection_id)

            provider = FakeEmbeddingProvider()
            store.upsert_embedding_success(
                image_id=red_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=np.asarray([1.0, 0.0], dtype=np.float32),
            )
            store.upsert_embedding_success(
                image_id=blue_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=np.asarray([0.0, 1.0], dtype=np.float32),
            )
            store.upsert_embedding_success(
                image_id=other_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=np.asarray([0.8, 0.2], dtype=np.float32),
            )
            store.upsert_embedding_success(
                image_id=video_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=np.asarray([1.0, 0.0], dtype=np.float32),
            )
            stats = store.embedding_stats(
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
            )
            self.assertEqual(stats["total"], 3)
            self.assertEqual(stats["ready"], 3)
            self.assertEqual(stats["pending"], 0)

            index = VectorIndex(
                store,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
            )
            service = SearchService(store=store, embedding_provider=provider, vector_index=index)
            raw_ids = [
                image_id
                for image_id, _score in index.search(
                    np.asarray([1.0, 0.0], dtype=np.float32),
                    top_k=10,
                )
            ]
            self.assertNotIn(video_id, raw_ids)
            self.assertIsNone(
                store.embedding_vector_for_image(
                    video_id,
                    model_name=provider.model_name,
                    model_revision=provider.model_revision,
                    embedding_dim=provider.dim,
                )
            )

            red_results = service.semantic_search("red subject").images
            self.assertEqual(red_results[0].id, red_id)
            self.assertGreater(red_results[0].score or 0, red_results[1].score or 0)

            blue_results = service.semantic_search("blue subject").images
            self.assertEqual(blue_results[0].id, blue_id)

            scoped_results = service.semantic_search(
                "red subject",
                folder_id=other_folder_id,
            )
            self.assertEqual(scoped_results.searchable_count, 1)
            self.assertEqual(scoped_results.images[0].id, other_id)

            nested_results = service.semantic_search(
                "red subject",
                folder_path_prefix=str(Path(tmp) / "library"),
            )
            self.assertEqual(nested_results.searchable_count, 2)
            self.assertEqual(nested_results.images[0].id, red_id)

            excluded_results = service.semantic_search(
                "red subject",
                excluded_folder_path_prefixes=[str(Path(tmp) / "library")],
            )
            self.assertEqual(excluded_results.searchable_count, 1)
            self.assertEqual([image.id for image in excluded_results.images], [other_id])

            excluded_collection_results = service.semantic_search(
                "red subject",
                excluded_collection_ids=[excluded_collection_id],
            )
            self.assertEqual(excluded_collection_results.searchable_count, 1)
            self.assertEqual([image.id for image in excluded_collection_results.images], [other_id])

            scoped_to_blue = service.semantic_search(
                "red subject",
                allowed_image_ids={blue_id},
            )
            self.assertEqual(scoped_to_blue.searchable_count, 1)
            self.assertEqual([image.id for image in scoped_to_blue.images], [blue_id])

            parent = store.create_collection("父分类")
            child = store.create_collection("子分类", parent_id=parent)
            store.assign_images_to_collection([blue_id, other_id], child)
            narrow_ids = {red_id, blue_id}
            for allowed_ids in (narrow_ids, narrow_ids | set(range(10_000, 11_000))):
                result = service.semantic_search(
                    "red subject",
                    allowed_image_ids=allowed_ids,
                    folder_path_prefix=Path(tmp).anchor,
                    collection_id=parent,
                )
                self.assertEqual([image.id for image in result.images], [blue_id])
            self.assertEqual(service.semantic_search("red subject", allowed_image_ids=set()).images, [])
            self.assertEqual(service.semantic_search("", allowed_image_ids=narrow_ids, limit=0).images, [])
            self.assertEqual(service.semantic_search("red subject", limit=-1).images, [])

            similar_results = service.similar_image_search(red_id)
            self.assertEqual(similar_results.searchable_count, 2)
            self.assertEqual([image.id for image in similar_results.images], [other_id])

            similar_scoped_to_blue = service.similar_image_search(
                red_id,
                allowed_image_ids={blue_id},
            )
            self.assertEqual(similar_scoped_to_blue.searchable_count, 1)
            self.assertEqual(similar_scoped_to_blue.images, [])

            store.mark_embedding_failed(
                image_id=red_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
                error_message="boom",
            )
            store.mark_embedding_processing(
                image_id=blue_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
            )
            self.assertEqual(
                store.retry_failed_embeddings(
                    model_name=provider.model_name,
                    model_revision=provider.model_revision,
                    embedding_dim=provider.dim,
                ),
                2,
            )
            stats = store.embedding_stats(
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
            )
            self.assertEqual(stats["pending"], 2)

    def test_similar_image_search_uses_contours_before_limiting_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            store = MetadataStore(directory / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(directory))
            provider = FakeEmbeddingProvider()

            def insert(name, box, color, vector):
                path = directory / f"{name}.png"
                pixels = Image.new("RGB", (96, 96), "black")
                ImageDraw.Draw(pixels).ellipse(box, fill=color)
                pixels.save(path)
                image_id = self._insert_image(store, folder_id, path, 1)
                store.upsert_embedding_success(
                    image_id=image_id, model_name=provider.model_name,
                    model_revision=provider.model_revision, vector=np.asarray(vector, dtype=np.float32),
                )
                return image_id

            same_box = (10, 12, 55, 50)
            reference = insert("reference", same_box, "white", [1, 0])
            displaced = insert("displaced", (46, 55, 91, 93), "white", [.98, .2])
            same_shape = insert("same-shape", same_box, "orange", [.9, .44])
            insert("weak-match", (56, 6, 90, 26), "white", [.2, .98])
            index = VectorIndex(store, model_name=provider.model_name,
                                model_revision=provider.model_revision, embedding_dim=provider.dim)
            service = SearchService(store=store, embedding_provider=provider, vector_index=index)

            self.assertEqual([im.id for im in service.similar_image_search(reference, limit=1).images], [same_shape])
            self.assertEqual([im.id for im in service.similar_image_search(reference).images], [same_shape, displaced])

    def test_similar_image_search_finds_renamed_copies_and_unindexed_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            store = MetadataStore(directory / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(directory))
            provider = FakeEmbeddingProvider()
            first = directory / "reference.png"
            exact = directory / "another-name.png"
            near = directory / "small-version.jpg"
            distractor = directory / "reference-unrelated.png"
            pixels = Image.new("RGB", (192, 192), "white")
            draw = ImageDraw.Draw(pixels)
            draw.ellipse((10, 16, 135, 110), fill="navy")
            draw.rectangle((19, 121, 172, 146), fill="orange")
            pixels.save(first)
            shutil.copyfile(first, exact)
            pixels.resize((96, 96), Image.Resampling.LANCZOS).save(near, quality=93)
            Image.new("RGB", (192, 192), "magenta").save(distractor)

            def insert(path):
                with Image.open(path) as image:
                    width, height = image.size
                stat = path.stat()
                image_id, _ = store.upsert_image(folder_id=folder_id, file_path=str(path), file_size=stat.st_size,
                                                 width=width, height=height, created_time_ns=None,
                                                 modified_time_ns=stat.st_mtime_ns)
                return image_id

            reference_id, exact_id, near_id, distractor_id = map(insert, (first, exact, near, distractor))
            for iid in (reference_id, exact_id):
                store.upsert_image_hash_record(build_image_hash_cache_record(store.get_image(iid), prefer_thumbnail=False))
            index = VectorIndex(store, model_name=provider.model_name,
                                model_revision=provider.model_revision, embedding_dim=provider.dim)
            service = SearchService(store=store, embedding_provider=provider, vector_index=index)
            self.assertIsNone(service.image_embedding(reference_id))
            result = service.similar_image_search(reference_id)
            self.assertEqual([image.id for image in result.images], [exact_id, near_id])
            self.assertEqual(result.images[0].score, 1)
            self.assertEqual(service.similar_image_search(reference_id, allowed_image_ids={distractor_id}).images, [])

    def test_color_search_orders_by_selected_color_without_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "library"
            root.mkdir()
            red_path = root / "red.jpg"
            blue_path = root / "blue.jpg"
            video_path = root / "clip.mp4"
            self._make_image(red_path, "red")
            self._make_image(blue_path, "blue")
            video_path.write_bytes(b"fake mp4 bytes")

            store = MetadataStore(Path(tmp) / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(root))
            red_id = self._insert_image(store, folder_id, red_path, 1)
            blue_id = self._insert_image(store, folder_id, blue_path, 2)
            video_id = self._insert_image(store, folder_id, video_path, 3)
            excluded_collection_id = store.create_collection("排除分类")
            store.assign_images_to_collection([red_id], excluded_collection_id)

            provider = FakeEmbeddingProvider()
            service = SearchService(
                store=store,
                embedding_provider=provider,
                vector_index=VectorIndex(
                    store,
                    model_name=provider.model_name,
                    model_revision=provider.model_revision,
                    embedding_dim=provider.dim,
                ),
            )

            result = service.color_search((255, 0, 0))
            self.assertEqual(result.searchable_count, 2)
            self.assertEqual(result.images[0].id, red_id)
            self.assertIn(blue_id, [image.id for image in result.images])
            self.assertNotIn(video_id, [image.id for image in result.images])
            self.assertGreater(result.images[0].score or 0, result.images[-1].score or 0)
            self.assertEqual(set(store.color_features_by_image_ids([red_id, blue_id])), {red_id, blue_id})

            scoped_result = service.color_search((255, 0, 0), allowed_image_ids={blue_id})
            self.assertEqual(scoped_result.searchable_count, 1)
            self.assertEqual([image.id for image in scoped_result.images], [blue_id])

            excluded_result = service.color_search(
                (255, 0, 0),
                excluded_folder_path_prefixes=[str(root)],
            )
            self.assertEqual(excluded_result.searchable_count, 0)
            self.assertEqual(excluded_result.images, [])

            excluded_collection_result = service.color_search(
                (255, 0, 0),
                excluded_collection_ids=[excluded_collection_id],
            )
            self.assertEqual(excluded_collection_result.searchable_count, 1)
            self.assertEqual([image.id for image in excluded_collection_result.images], [blue_id])

    def test_color_search_batches_missing_feature_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "library"
            root.mkdir()
            store = MetadataStore(Path(tmp) / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(root))
            for index in range(5):
                image_path = root / f"{index}.jpg"
                self._make_image(image_path, "red")
                self._insert_image(store, folder_id, image_path, index + 1)

            provider = FakeEmbeddingProvider()
            service = SearchService(
                store=store,
                embedding_provider=provider,
                vector_index=VectorIndex(
                    store,
                    model_name=provider.model_name,
                    model_revision=provider.model_revision,
                    embedding_dim=provider.dim,
                ),
            )

            with (
                patch.object(SearchService, "_COLOR_FEATURE_WRITE_BATCH_SIZE", 2),
                patch.object(
                    store,
                    "upsert_color_feature_successes",
                    wraps=store.upsert_color_feature_successes,
                ) as success_writer,
            ):
                result = service.color_search((255, 0, 0))

            self.assertEqual(result.searchable_count, 5)
            self.assertEqual(success_writer.call_count, 3)
            self.assertEqual(len(store.color_features_by_image_ids([image.id for image in result.images])), 5)

    def test_vector_index_upsert_and_remove_keep_loaded_index_current(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MetadataStore(Path(tmp) / "eidory.sqlite3")
            store.initialize()
            folder_id = store.add_folder(str(Path(tmp) / "library"))
            first_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "first.jpg", 1)
            second_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "second.jpg", 2)
            third_id = self._insert_image(store, folder_id, Path(tmp) / "library" / "third.jpg", 3)
            provider = FakeEmbeddingProvider()
            for image_id, vector in (
                (first_id, np.asarray([1.0, 0.0], dtype=np.float32)),
                (second_id, np.asarray([0.0, 1.0], dtype=np.float32)),
            ):
                store.upsert_embedding_success(
                    image_id=image_id,
                    model_name=provider.model_name,
                    model_revision=provider.model_revision,
                    vector=vector,
                )
            index = VectorIndex(
                store,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
            )

            initial_scores = dict(index.search(np.asarray([1.0, 0.0], dtype=np.float32), top_k=2))
            self.assertAlmostEqual(initial_scores[first_id], 1.0, places=6)

            updated_vector = np.asarray([0.0, 1.0], dtype=np.float32)
            store.upsert_embedding_success(
                image_id=first_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=updated_vector,
            )
            index.upsert(first_id, updated_vector)
            updated_scores = dict(index.search(np.asarray([1.0, 0.0], dtype=np.float32), top_k=2))
            self.assertAlmostEqual(updated_scores[first_id], 0.0, places=6)

            third_vector = np.asarray([1.0, 0.0], dtype=np.float32)
            store.upsert_embedding_success(
                image_id=third_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                vector=third_vector,
            )
            index.upsert(third_id, third_vector)
            self.assertIn(
                third_id,
                [image_id for image_id, _score in index.search(third_vector, top_k=3)],
            )

            store.mark_embedding_failed(
                image_id=third_id,
                model_name=provider.model_name,
                model_revision=provider.model_revision,
                embedding_dim=provider.dim,
                error_message="boom",
            )
            index.remove(third_id)
            self.assertNotIn(
                third_id,
                [image_id for image_id, _score in index.search(third_vector, top_k=3)],
            )

    def test_adaptive_candidate_limit(self) -> None:
        self.assertEqual(adaptive_candidate_limit(0), 0)
        self.assertEqual(adaptive_candidate_limit(300), 300)
        self.assertEqual(adaptive_candidate_limit(2_000), 2_000)
        self.assertEqual(adaptive_candidate_limit(20_000), 20_000)
        self.assertEqual(adaptive_candidate_limit(100_000), 100_000)

    @staticmethod
    def _insert_image(store: MetadataStore, folder_id: int, path: Path, mtime_ns: int) -> int:
        image_id, _state = store.upsert_image(
            folder_id=folder_id,
            file_path=str(path),
            file_size=123,
            width=10,
            height=10,
            created_time_ns=None,
            modified_time_ns=mtime_ns,
        )
        return image_id

    @staticmethod
    def _make_image(path: Path, color: str) -> None:
        image = Image.new("RGB", (64, 48), color=color)
        image.save(path)


if __name__ == "__main__":
    unittest.main()
