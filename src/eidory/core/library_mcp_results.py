from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, replace
from io import BytesIO
import math
import secrets
import time
from typing import TypeVar

import numpy as np
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image, ImageDraw
from typing_extensions import NotRequired, TypedDict

from eidory.core.image_loader import open_local_image, srgb_pixels
from eidory.core.library_filters import AppliedFilters, FilterRequest, LibraryFilterResolver
from eidory.core.library_search import evaluate_library_filters, refine_ranked_images, search_exclusions, visible_library_images
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_service import SearchService
from eidory.models import ImageItem

T = TypeVar("T")


class ImageSummary(TypedDict):
    image_id: int
    file_name: str
    width: int | None
    height: int | None


class SearchHit(ImageSummary):
    score: float | None


class SearchResults(TypedDict):
    result_id: str
    images: list[SearchHit]
    searchable_count: int
    folder_id: int | None
    applied_filters: NotRequired[AppliedFilters]
    scope_label: NotRequired[str]
    matching_count: NotRequired[int]
    base_count: NotRequired[int]


class ShownResults(TypedDict):
    shown_count: int


class ReferencePreview(TypedDict):
    confirmation_id: str
    name: str
    images: list[ImageSummary]


class SavedReference(TypedDict):
    project_id: int
    name: str
    image_count: int


@dataclass
class ReferenceDraft:
    name: str
    images: list[ImageSummary]
    saved: SavedReference | None = None


def image_summary(image: ImageItem) -> ImageSummary:
    return {"image_id": image.id, "file_name": image.file_name, "width": image.width, "height": image.height}


class ResultBatches:
    """Track ordered results and save previews inside one MCP server's lifetime."""

    _lifetime = 3600
    _capacity = 64

    def __init__(self, store: MetadataStore, search: SearchService):
        self.store = store
        self.search = search
        self._batches: OrderedDict[str, tuple[float, SearchResults]] = OrderedDict()
        self._drafts: OrderedDict[str, tuple[float, ReferenceDraft]] = OrderedDict()

    def _remember(self, cache: OrderedDict[str, tuple[float, T]], value: T) -> str:
        key = secrets.token_urlsafe(18)
        now = time.monotonic()
        while cache and (len(cache) >= self._capacity or next(iter(cache.values()))[0] <= now):
            cache.popitem(last=False)
        cache[key] = (now + self._lifetime, value)
        return key

    def _lookup(self, cache: OrderedDict[str, tuple[float, T]], key: str, message: str) -> T:
        entry = cache.get(key)
        if entry is None or entry[0] <= time.monotonic():
            cache.pop(key, None)
            raise ToolError(message)
        return entry[1]

    def exclusions(self) -> dict:
        return search_exclusions(self.store)

    def visible_images(self, image_ids: list[int], *, require_all: bool = True) -> list[ImageItem]:
        images = visible_library_images(self.store, image_ids, **self.exclusions())
        if require_all and len(images) != len(image_ids):
            raise ToolError("One or more images are unavailable in the searchable library.")
        return images

    def remember(self, images: list[ImageItem], searchable_count: int, folder_id: int | None, *,
                 applied_filters: AppliedFilters | None = None, scope_label: str = '',
                 matching_count: int | None = None, base_count: int | None = None) -> SearchResults:
        hits: list[SearchHit] = []
        for image in images:
            score = image.score
            hits.append({**image_summary(image), "score": round(float(score), 5)
                         if score is not None and math.isfinite(score) else None})
        result: SearchResults = {"result_id": "", "images": hits,
                                 "searchable_count": searchable_count, "folder_id": folder_id}
        if applied_filters is not None:
            result['applied_filters'] = applied_filters
            result['scope_label'] = scope_label
            result['matching_count'] = len(images) if matching_count is None else matching_count
            if base_count is not None:
                result['base_count'] = base_count
        result["result_id"] = self._remember(self._batches, result)
        return result

    def batch(self, result_id: str) -> SearchResults:
        return self._lookup(self._batches, result_id, "Results expired or were not found. Search again or use explicit image IDs.")

    def resolve_ids(self, result_id: str | None, image_ids: list[int] | None) -> list[int]:
        requested = list(dict.fromkeys(image_ids or []))
        if result_id is not None:
            batch_ids = [image["image_id"] for image in self.batch(result_id)["images"]]
            if not requested:
                return batch_ids
            if not set(requested).issubset(batch_ids):
                raise ToolError("Every selected image must belong to the specified result batch.")
        elif not requested:
            raise ToolError("Supply a result ID or an ordered list of image IDs.")
        return requested

    def refine(self, result_id: str, include: str | None, exclude: str | None,
               include_strength: int, exclude_strength: int, distinct_scenes: bool, limit: int,
               filters: FilterRequest | None = None) -> SearchResults:
        include = (include or "").strip()
        exclude = (exclude or "").strip()
        batch = self.batch(result_id)
        ids = [item["image_id"] for item in batch["images"]]
        available = self.visible_images(ids, require_all=False)

        original_scores = {item["image_id"]: item["score"] for item in batch["images"]}
        base = [replace(image, score=original_scores[image.id]) for image in available]
        exclusions = self.exclusions()
        if filters is None:
            kept = refine_ranked_images(self.search, base, include=include, exclude=exclude,
                                        include_strength=include_strength, exclude_strength=exclude_strength, **exclusions)
            applied = None
        else:
            resolver = LibraryFilterResolver(self.store, exclusions['excluded_collection_ids'])
            resolved = resolver.resolve(
                filters,
                require=({'kind': 'semantic', 'value': include, 'strength': include_strength},) if include else (),
                exclude=({'kind': 'semantic', 'value': exclude, 'strength': exclude_strength},) if exclude else (),
            )
            kept, _ = evaluate_library_filters(self.store, self.search, resolved.plan, base=base)
            applied = resolved.applied
        if distinct_scenes:
            kept = self._distinct_scenes(kept)
        return self.remember(kept[:limit], len(available), batch['folder_id'], applied_filters=applied,
                             scope_label=batch.get('scope_label', ''), matching_count=len(kept), base_count=len(ids))

    def _distinct_scenes(self, images: list[ImageItem]) -> list[ImageItem]:
        # Retain the first result in each near-identical group, using the active model's embeddings.
        representatives = []
        kept = []
        for image in images:
            vector = self.search.image_embedding(image.id)
            if vector is not None:
                norm = np.linalg.norm(vector)
                if np.isfinite(norm) and norm > 0:
                    unit = vector / norm
                    if any(float(np.dot(unit, other)) >= 0.94 for other in representatives):
                        continue
                    representatives.append(unit)
            kept.append(image)
        return kept

    def prepare_reference(self, name: str, ids: list[int]) -> ReferencePreview:
        name = name.strip()
        if not name or not ids:
            raise ToolError("Name the reference set and select at least one image.")
        images = [image_summary(image) for image in self.visible_images(ids)]
        key = self._remember(self._drafts, ReferenceDraft(name, images))
        return {"confirmation_id": key, "name": name, "images": images}

    def save_reference(self, confirmation_id: str) -> tuple[SavedReference, bool]:
        draft = self._lookup(self._drafts, confirmation_id, "Save preview expired or was not found. Prepare the list again.")
        if draft.saved is not None:
            return draft.saved, False
        ids = [image["image_id"] for image in draft.images]
        if [image_summary(image) for image in self.visible_images(ids, require_all=False)] != draft.images:
            raise ToolError("The selected images changed. Prepare and confirm an updated list.")
        try:
            project_id = self.store.create_temporary_project(draft.name, ids, kind="search", require_available=True)
        except ValueError as exc:
            raise ToolError("The selected images changed. Prepare and confirm an updated list.") from exc
        project = self.store.get_temporary_project(project_id)
        draft.saved = {"project_id": project_id, "name": project.name if project else draft.name,
                       "image_count": len(ids)}
        return draft.saved, True


def thumbnail_sheet(images: list[ImageItem]) -> CallToolResult:
    if not images:
        return CallToolResult(content=[TextContent(type="text", text="There are no images to preview.")],
                              structured_content={"images": []})
    columns = min(len(images), 4)
    tile_width, tile_height, header = 264, 216, 24
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#222222")
    draw = ImageDraw.Draw(sheet)
    entries = []
    for index, image in enumerate(images):
        x, y = (index % columns) * tile_width, (index // columns) * tile_height
        draw.text((x + 8, y + 5), str(index + 1), fill="white")
        size = (tile_width - 16, tile_height - header - 8)
        preview = _load_tile(image, size)
        if preview is None:
            draw.text((x + 34, y + 5), "Preview unavailable", fill="#CCCCCC")
        else:
            x_offset = (tile_width - preview.width) // 2
            y_offset = header + (size[1] - preview.height) // 2
            sheet.paste(preview, (x + x_offset, y + y_offset), preview if preview.mode == "RGBA" else None)
        entries.append({**image_summary(image), "position": index + 1, "preview_available": preview is not None})

    buffer = BytesIO()
    sheet.save(buffer, format="JPEG", quality=82, optimize=True)
    labels = "\n".join(f"{item['position']}. {item['file_name']} (image ID {item['image_id']})"
                       for item in entries)
    return CallToolResult(
        content=[TextContent(type="text", text=labels),
                 ImageContent(type="image", mime_type="image/jpeg", data=base64.b64encode(buffer.getvalue()).decode("ascii"))],
        structured_content={"images": entries},
    )


def _load_tile(image: ImageItem, size: tuple[int, int]) -> Image.Image | None:
    for path in (image.thumbnail_path, image.file_path):
        if not path:
            continue
        try:
            with open_local_image(path) as source:
                if source.format == "JPEG":
                    source.draft("RGB", size)
                if source.width * source.height > 24_000_000:
                    continue
                oriented = srgb_pixels(source, strict=False)
                oriented.thumbnail(size, Image.Resampling.LANCZOS)
                return oriented
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    return None
