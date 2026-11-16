from __future__ import annotations

from dataclasses import replace

from eidory.core.filter_engine import FilterEngine, semantic_refinement_matches
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_filters import FilterPlan, SearchFilter
from eidory.core.search_service import SearchService
from eidory.models import ImageItem


def search_exclusions(store: MetadataStore) -> dict:
    return {
        "excluded_folder_path_prefixes": store.list_search_excluded_folder_prefixes(),
        "excluded_collection_ids": store.list_search_excluded_collection_ids(),
    }


def visible_library_images(store: MetadataStore, image_ids: list[int], **exclusions) -> list[ImageItem]:
    if not image_ids:
        return []
    images = store.list_images(image_ids=image_ids, limit=None, **exclusions)
    by_id = {image.id: image for image in images}
    return [by_id[image_id] for image_id in image_ids if image_id in by_id]


def refine_ranked_images(
    search: SearchService, images: list[ImageItem], *, include: str = "", exclude: str = "",
    include_strength: int = 50, exclude_strength: int = 80, **exclusions,
) -> list[ImageItem]:
    ids = {image.id for image in images}
    if not ids:
        return []

    def matches(query: str, strength: int) -> list[ImageItem]:
        result = search.semantic_search(query, allowed_image_ids=ids, limit=len(ids), **exclusions)
        candidates = [image for image in result.images if image.id in ids]
        return semantic_refinement_matches(SearchFilter("semantic", query, strength), candidates)

    kept = matches(include, include_strength) if include else images
    if exclude:
        removed = {image.id for image in matches(exclude, exclude_strength)}
        kept = [image for image in kept if image.id not in removed]
    return kept


def refresh_ranked_images(store: MetadataStore, images: list[ImageItem], **exclusions) -> list[ImageItem]:
    scores = {image.id: image.score for image in images}
    visible = visible_library_images(store, list(scores), **exclusions)
    return [replace(image, score=scores[image.id]) for image in visible]


def evaluate_library_filters(
    store: MetadataStore, search: SearchService, plan: FilterPlan, *,
    base: list[ImageItem] | None = None, **scope,
) -> tuple[list[ImageItem], int]:
    if base is None:
        base = store.list_images(limit=None, **scope)
    result = FilterEngine(store, search).evaluate(plan, base)
    return [image for image in result.images if image.id not in result.excluded_image_ids], result.scope_count
