from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from eidory.core.ai_vision import ai_vision_label
from eidory.models import ImageItem


SearchFilterValue = str | tuple[int, int, int] | int


@dataclass(frozen=True)
class SearchFilter:
    kind: str
    value: SearchFilterValue
    score_threshold: int | None = None


@dataclass(frozen=True)
class FilterGroup:
    filters: tuple[SearchFilter, ...] = ()
    match_mode: str = "all"

    def __post_init__(self) -> None:
        if self.match_mode not in {"all", "any"}:
            raise ValueError("filter group mode must be all or any")


@dataclass(frozen=True)
class FilterPlan:
    # Groups are OR-ed; conditions within a group use its explicit mode.
    include: tuple[FilterGroup, ...] = ()
    exclude: tuple[FilterGroup, ...] = ()
    quick_include: SearchFilter | None = None
    quick_exclude: SearchFilter | None = None
    # Node keywords form a candidate set. Editable groups can only narrow it.
    reference: tuple[SearchFilter, ...] = ()

    @property
    def refinement_include(self) -> tuple[SearchFilter, ...]:
        return tuple(f for group in self.include for f in group.filters) + ((self.quick_include,) if self.quick_include else ())

    @property
    def positive_filters(self) -> tuple[SearchFilter, ...]:
        return self.reference + self.refinement_include

    @property
    def negative_filters(self) -> tuple[SearchFilter, ...]:
        return tuple(f for group in self.exclude for f in group.filters) + ((self.quick_exclude,) if self.quick_exclude else ())

    @property
    def has_conditions(self) -> bool:
        return bool(self.positive_filters or self.negative_filters)

    @property
    def has_refinements(self) -> bool:
        return bool(self.refinement_include or self.negative_filters)

    def with_grouped_quick_filters(self) -> "FilterPlan":
        """Express older saved searches using only the editable group rules."""
        if self.quick_include is None and self.quick_exclude is None:
            return self
        include, exclude = self.include, self.exclude
        if self.quick_include is not None:
            # The old keep field was required in every alternative. Distribute
            # it across an ANY group so loading a preset cannot broaden it.
            required = self.quick_include
            groups = []
            for group in include:
                if not group.filters:
                    continue
                alternatives = ((f,) for f in group.filters) if group.match_mode == "any" else (group.filters,)
                for terms in alternatives:
                    groups.append(FilterGroup(tuple(dict.fromkeys((required, *terms)))))
            include = tuple(dict.fromkeys(groups)) or (FilterGroup((required,)),)
        if self.quick_exclude is not None:
            # The old exclude field independently removed its matches.
            groups = tuple(group for group in exclude if group.filters)
            if len(groups) == 1 and (len(groups[0].filters) == 1 or groups[0].match_mode == "any"):
                terms = tuple(dict.fromkeys((self.quick_exclude, *groups[0].filters)))
                exclude = (FilterGroup(terms, "any"),)
            else:
                exclude = (FilterGroup((self.quick_exclude,)), *groups)
        return replace(self, include=include, exclude=exclude, quick_include=None, quick_exclude=None)

    def with_reference_keywords(self, names: Sequence[str]) -> 'FilterPlan':
        if not names:
            return self
        groups = list(self.include)
        previous = self.reference
        if not previous:
            # Older node sessions stored their generated keywords in the first
            # matching keep group. Keep any separately added filters editable.
            name_set = set(names)
            for i, group in enumerate(groups):
                original = tuple(f for f in group.filters if f.kind == 'semantic' and f.value in name_set)
                if original:
                    previous = original
                    remaining = tuple(f for f in group.filters if f not in original)
                    if remaining:
                        groups[i] = replace(group, filters=remaining)
                    else:
                        groups.pop(i)
                    break
        strengths = {f.value: f.score_threshold for f in previous}
        reference = tuple(SearchFilter('semantic', name, strengths.get(name, 50)) for name in names)
        return replace(self, include=tuple(groups), reference=reference)

    def to_payload(self) -> dict[str, object]:
        def groups(values):
            return [{"match_mode": g.match_mode, "filters": [search_filter_to_payload(f) for f in g.filters]} for g in values]
        result = {"include": groups(self.include), "exclude": groups(self.exclude)}
        for key in ("quick_include", "quick_exclude"):
            if condition := getattr(self, key):
                result[key] = search_filter_to_payload(condition)
        if self.reference:
            result['reference'] = [search_filter_to_payload(f) for f in self.reference]
        return result

    @classmethod
    def from_payload(cls, payload: object, *, reference_names: Sequence[str] | None = None) -> "FilterPlan":
        if not isinstance(payload, dict):
            raise ValueError("invalid filter plan")
        def groups(key):
            raw_groups = payload.get(key, [])
            if not isinstance(raw_groups, list):
                raise ValueError("invalid filter groups")
            result = []
            for raw in raw_groups:
                if not isinstance(raw, dict) or not isinstance(raw.get("filters"), list):
                    raise ValueError("invalid filter group")
                filters = tuple(search_filter_from_payload(f) for f in raw["filters"])
                if any(f is None for f in filters):
                    raise ValueError("invalid filter condition")
                result.append(FilterGroup(filters, str(raw.get("match_mode", "all"))))
            return tuple(result)
        def quick(key):
            if key not in payload:
                return None
            result = search_filter_from_payload(payload[key])
            if result is None or result.kind not in {"filename", "semantic"} or not str(result.value).strip():
                raise ValueError("invalid quick search")
            return result
        raw_reference = payload.get('reference', [])
        if not isinstance(raw_reference, list):
            raise ValueError('invalid node search keywords')
        reference = tuple(search_filter_from_payload(f) for f in raw_reference)
        if any(f is None or f.kind != 'semantic' or not str(f.value).strip() for f in reference):
            raise ValueError('invalid node search keyword')
        plan = cls(groups("include"), groups("exclude"), quick("quick_include"), quick("quick_exclude"), reference)
        if reference_names:
            # Older node sessions stored their reference keywords together in
            # an ANY group. Extract them before distributing a legacy quick gate.
            plan = plan.with_reference_keywords(reference_names)
        return plan.with_grouped_quick_filters()


@dataclass(frozen=True)
class SearchChainResult:
    images: list[ImageItem]
    semantic_searchable_count: int = 0
    semantic_candidate_limit: int = 0
    similar_searchable_count: int = 0
    similar_candidate_limit: int = 0
    color_searchable_count: int = 0
    color_indexed_count: int = 0
    color_candidate_limit: int = 0
    filters_applied: bool = False
    excluded_image_ids: frozenset[int] = frozenset()
    filter_matches: dict[SearchFilter, tuple[ImageItem, ...]] = field(default_factory=dict)
    scope_count: int = 0
    evaluated_plan: FilterPlan | None = None
    # Full original scope in display rank order, before any strength cutoff.
    # Keep it so loosening a slider can restore previously hidden pictures.
    ranked_scope_images: tuple[ImageItem, ...] | None = None
    reference_queries: tuple[str, ...] = ()
    reference_matches: dict[SearchFilter, tuple[ImageItem, ...]] = field(default_factory=dict)
    refinement_matches: dict[SearchFilter, tuple[ImageItem, ...]] = field(default_factory=dict)
    reference_raw_matches: dict[SearchFilter, tuple[ImageItem, ...]] = field(default_factory=dict)
    joint_semantic_scores: dict[str, tuple[ImageItem, ...]] = field(default_factory=dict)
    all_keep_image_ids: frozenset[int] = frozenset()
    exact_name_matches: tuple[ImageItem, ...] = ()
    condition_match_counts: dict[SearchFilter, int] = field(default_factory=dict)


VALID_FILTER_KINDS = {
    "semantic",
    "similar",
    "keyword",
    "filename",
    "color",
    "tag",
    "file_type",
    "orientation",
    "size",
    "ai_vision",
    "collection",
    "status",
    "annotation",
}
SCORED_FILTER_KINDS = {"semantic", "similar", "color"}


def search_filter_to_payload(search_filter: SearchFilter) -> dict[str, object]:
    value = search_filter.value
    if isinstance(value, tuple):
        value = list(value)
    payload: dict[str, object] = {"kind": search_filter.kind, "value": value}
    if search_filter.score_threshold is not None:
        payload["score_threshold"] = search_filter.score_threshold
    return payload


def search_filter_from_payload(payload: object) -> SearchFilter | None:
    if not isinstance(payload, dict):
        return None
    kind = payload.get("kind")
    value = payload.get("value")
    if kind not in VALID_FILTER_KINDS:
        return None
    score_threshold = _score_threshold_from_payload(payload.get("score_threshold"))
    if kind == "similar":
        try:
            image_id = int(value)
        except (TypeError, ValueError):
            return None
        if image_id <= 0:
            return None
        return SearchFilter("similar", image_id, score_threshold)
    if kind == "color":
        rgb = _rgb_from_payload(value)
        return SearchFilter("color", rgb, score_threshold) if rgb is not None else None
    if not isinstance(value, str):
        return None
    if kind == "annotation" and value != "present":
        return None
    return SearchFilter(str(kind), value, score_threshold if kind in SCORED_FILTER_KINDS else None)


def _score_threshold_from_payload(value: object) -> int | None:
    if value is None:
        return None
    try:
        threshold = int(value)
    except (TypeError, ValueError):
        return None
    return max(0, min(100, threshold))


def _rgb_from_payload(value: object) -> tuple[int, int, int] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    try:
        rgb = tuple(int(part) for part in value)
    except (TypeError, ValueError):
        return None
    if any(part < 0 or part > 255 for part in rgb):
        return None
    return rgb


def last_score_filter_kind(filters: Sequence[SearchFilter]) -> str | None:
    for search_filter in reversed(filters):
        if search_filter.kind in SCORED_FILTER_KINDS:
            return search_filter.kind
    return None


def format_filter_chain(filters: Sequence[SearchFilter]) -> str:
    if not filters:
        return "无"
    return " > ".join(filter_label(search_filter) for search_filter in filters)


def filter_label(search_filter: SearchFilter) -> str:
    if search_filter.kind == "semantic":
        return f"语义：{search_filter.value}"
    if search_filter.kind == "similar":
        return "以图搜图 · 参考图"
    if search_filter.kind == "keyword":
        return f"关键词：{search_filter.value}"
    if search_filter.kind == "filename":
        return f"文件名：{search_filter.value}"
    if search_filter.kind == "color":
        return f"颜色：{format_color_hex(search_filter.value)}"  # type: ignore[arg-type]
    if search_filter.kind == "tag":
        return f"标签：{search_filter.value}"
    if search_filter.kind == "collection":
        return f"文件夹：{search_filter.value}"
    if search_filter.kind == "file_type":
        return f"类型：{file_type_filter_label(str(search_filter.value))}"
    if search_filter.kind == "status":
        return "状态：" + {"favorite": "旧收藏", "unindexed": "未索引", "missing": "源文件丢失", "available": "文件可用"}.get(str(search_filter.value), str(search_filter.value))
    if search_filter.kind == "annotation":
        return "标记：含有标记"
    if search_filter.kind == "orientation":
        return f"方向：{orientation_filter_label(str(search_filter.value))}"
    if search_filter.kind == "size":
        return f"尺寸：{size_filter_label(str(search_filter.value))}"
    if search_filter.kind == "ai_vision":
        field, value = ai_vision_filter_parts(str(search_filter.value))
        return f"AI：{ai_vision_label(field, value)}" if field and value else f"AI：{search_filter.value}"
    return str(search_filter.value)


def ai_vision_filter_parts(value: str) -> tuple[str, str]:
    if ":" not in value:
        return "", ""
    field, raw_value = value.split(":", 1)
    field = field.strip()
    raw_value = raw_value.strip()
    return field, raw_value


def format_color_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def file_type_filter_label(value: str) -> str:
    labels = {
        "media:image": "图片",
        "media:video": "视频",
        "ext:.jpg": "JPG",
        "ext:.jpeg": "JPEG",
        "ext:.png": "PNG",
        "ext:.webp": "WebP",
        "ext:.mp4": "MP4",
        "ext:.mov": "MOV",
        "ext:.m4v": "M4V",
        "ext:.avi": "AVI",
        "ext:.mkv": "MKV",
        "ext:.webm": "WebM",
    }
    return labels.get(value, value)


def orientation_filter_label(value: str) -> str:
    return {
        "landscape": "横图",
        "portrait": "竖图",
        "square": "正方形",
    }.get(value, value)


def size_filter_label(value: str) -> str:
    return {
        "large": "大图 >= 2MP",
        "small": "小图 <= 0.5MP",
    }.get(value, value)
