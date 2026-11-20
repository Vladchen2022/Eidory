from __future__ import annotations

from dataclasses import replace
from collections.abc import Sequence
from math import ceil, isfinite
from pathlib import Path
from unicodedata import normalize

import numpy as np

from eidory.core.media_types import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter, SearchChainResult
from eidory.core.search_service import SearchService
from eidory.models import ImageItem


def balanced_rank(base, conditions, raw_matches, *, preferred=None):
    """Deterministic round-robin rank: every target gets a chance on the first screen."""
    conditions = sorted(set(conditions), key=lambda f: (f.kind, str(f.value)))
    if len(conditions) < 2:
        return list(base)
    queues = {f: iter(sorted(raw_matches[f], key=lambda im: (-(im.score or 0), im.id))) for f in conditions}
    if preferred in queues:
        first = queues.pop(preferred)
        queues = [queue for other in queues.values() for queue in (first, other)]
    else:
        queues = list(queues.values())
    seen, result = set(), []
    while queues:
        active = []
        for queue in queues:
            for im in queue:
                if im.id not in seen:
                    seen.add(im.id)
                    result.append(im)
                    active.append(queue)
                    break
        queues = active
    result.extend(im for im in base if im.id not in seen)
    return result


def matching_group_ids(group: FilterGroup, matches: dict[SearchFilter, set[int]]) -> set[int]:
    """Empty groups never match; an empty include section is handled as all."""
    if not group.filters:
        return set()
    values = [matches[f] for f in group.filters]
    return set.union(*values) if group.match_mode == "any" else set.intersection(*values)


def threshold_matches(condition: SearchFilter, images: Sequence[ImageItem]) -> list[ImageItem]:
    strength = condition.score_threshold or 0
    if condition.kind not in {"semantic", "similar", "color"} or (strength <= 0 and condition.kind != "semantic"):
        return list(images)
    scores = [float(image.score) for image in images if image.score is not None and isfinite(image.score)]
    if not scores:
        return []
    # Evaluate relative strength against this condition's ENTIRE base scope.
    # Other positive/negative conditions never change this reference range.
    high = max(scores)
    low = 0.0 if condition.kind == "color" else min(scores)
    threshold = low + (high - low) * max(0, min(100, strength)) / 100.0
    if condition.kind == "semantic":
        # Absolute cosine floor for local Jina CLIP image/text scores. The scope's
        # best picture can itself be irrelevant. Strength 0/50/100 uses .20/.25/.30.
        threshold = max(threshold, .20 + .001 * max(0, min(100, strength)))
    return [image for image in images if image.score is not None and isfinite(image.score) and image.score >= threshold - 1e-8]


def semantic_refinement_matches(condition: SearchFilter, images: Sequence[ImageItem]) -> list[ImageItem]:
    """Keep the relative cutoff while rejecting weak matches in small candidate sets."""
    return [image for image in threshold_matches(condition, images) if image.score is not None and image.score >= .22]


def _reference_tail(images, fraction, score_floor, *, small_scope_allowance):
    scores = np.asarray([im.score for im in images if im.score is not None], dtype=np.float32)
    scores = scores[np.isfinite(scores)]
    if not scores.size:
        return ()
    # Use the strong end of each term's own score distribution. A midpoint
    # between its best and worst images admits thousands of weak candidates.
    count = max(ceil(len(scores) * fraction), min(small_scope_allowance, ceil(len(scores) * .20)))
    kth = len(scores) - count
    cutoff = max(score_floor, float(np.partition(scores, kth)[kth]))
    # Scores originate in the float32 vector index. Preserve exact boundary
    # membership when other SearchService implementations return Python floats.
    return tuple(im for im in images if im.score is not None and isfinite(im.score) and im.score + 1e-7 >= cutoff)


def _reference_matches(plan, raw_matches):
    if not plan.reference:
        return {}
    overview = plan.reference[0]
    context_ids = {im.id for im in _reference_tail(raw_matches[overview], .10, .20, small_scope_allowance=6)}
    matches = {}
    for condition in plan.reference:
        strength = 50 if condition.score_threshold is None else max(0, min(100, condition.score_threshold))
        fraction = .04 * .2 ** (strength / 50)
        allowance = max(1, ceil(8 * (1 - strength / 100)))
        candidates = _reference_tail(raw_matches[condition], fraction, .22, small_scope_allowance=allowance)
        matches[condition] = (candidates if condition == overview else
                              tuple(im for im in candidates if im.id in context_ids))
    return matches


def result_filter_matches(result, condition):
    if condition in result.reference_matches:
        return result.reference_matches[condition]
    if condition in result.refinement_matches:
        return result.refinement_matches[condition]
    return threshold_matches(condition, result.filter_matches.get(condition, ()))


def rank_phrase_results(images, result):
    ranked = result.ranked_scope_images or images
    primary = next(iter(result.reference_matches.values()), ())
    if result.reference_matches:
        scene = {im.id: im.score for im in primary}
        details = {}
        for matches in tuple(result.reference_matches.values())[1:]:
            for im in matches:
                details[im.id] = max(details.get(im.id, 0), im.score)
        ordered = sorted(images, key=lambda im: (0, -scene[im.id], im.id) if im.id in scene else
                         (1, -details[im.id], im.id) if im.id in details else (2, 0, im.id))
        return [replace(im, score=max(scene.get(im.id, 0), details.get(im.id, 0)))
                if im.id in scene or im.id in details else im for im in ordered]
    ranks = {im.id: i for i, im in enumerate(ranked)}
    return sorted(images, key=lambda im: ranks.get(im.id, len(ranks)))


def same_filter_criteria(first: FilterPlan | None, second: FilterPlan) -> bool:
    """Strength changes are safe to replay; scope/rule changes require a query."""
    def criteria(plan):
        return (tuple(tuple((g.match_mode, tuple((f.kind, f.value) for f in g.filters))
                            for g in getattr(plan, section)) for section in ("include", "exclude")),
                tuple((f.kind, f.value) if f else None for f in (plan.quick_include, plan.quick_exclude)),
                tuple((f.kind, f.value) for f in plan.reference))
    return first is not None and criteria(first) == criteria(second)


def joint_semantic_query(group: FilterGroup, quick_include: SearchFilter | None = None) -> str | None:
    if group.match_mode != 'all':
        return None
    conditions = (*group.filters, quick_include)
    terms = {str(f.value).strip() for f in conditions if f is not None and f.kind == 'semantic'} - {''}
    if len(terms) < 2:
        return None
    return '同一画面中同时出现' + '和'.join(sorted(terms, key=lambda term: (len(term), term)))


def matching_plan_ids(plan, matches, base_ids):
    """Only the independent condition memberships decide which images qualify."""
    includes = [group for group in plan.include if group.filters]
    positive = set() if includes else set(base_ids)
    all_keep = set()
    for group in includes:
        ids = matching_group_ids(group, matches)
        positive.update(ids)
        if group.match_mode == 'all':
            all_keep.update(ids)
    if plan.quick_include:
        positive &= matches[plan.quick_include]
        all_keep &= matches[plan.quick_include]
    excluded = set().union(*(matching_group_ids(group, matches) for group in plan.exclude))
    if plan.quick_exclude:
        excluded |= matches[plan.quick_exclude]
    return positive, excluded & positive, frozenset(all_keep)


def evaluate_plan_matches(plan, raw_matches, matches, base_ids, reference, joint_scores=None):
    if not plan.reference:
        return (*matching_plan_ids(plan, matches, base_ids), {})
    # Every editable rule shares the unfiltered candidate set, so OR groups
    # cannot widen it and changing one rule cannot shift another rule's cutoff.
    candidates = {im.id for hits in reference.values() for im in hits}
    refined = {}
    for condition in dict.fromkeys((*plan.refinement_include, *plan.negative_filters)):
        local = [im for im in raw_matches[condition] if im.id in candidates]
        selected = (semantic_refinement_matches(condition, local) if condition.kind == 'semantic'
                    else threshold_matches(condition, local))
        refined[condition] = tuple(selected)
    refined_ids = {condition: {im.id for im in hits} for condition, hits in refined.items()}
    return (*matching_plan_ids(plan, refined_ids, candidates), refined)


def _exact_name_matches(images, conditions):
    def name_key(value):
        return normalize('NFC', value.casefold())

    terms = {name_key(str(condition.value).strip()) for condition in conditions if condition.kind == 'semantic'}
    if not terms:
        return ()
    matches = []
    for image in images:
        name = name_key(image.file_name)
        if name in terms or Path(name).stem in terms:
            matches.append(image)
    return tuple(sorted(matches, key=lambda im: (name_key(im.file_name), name_key(im.file_path), im.id)))


def _condition_match_counts(matches, reference, refined):
    counts = {condition: len(hits) for condition, hits in reference.items()}
    counts.update({condition: len(hits) for condition, hits in (refined or matches).items()})
    return counts


def rethreshold_result(result: SearchChainResult, plan: FilterPlan) -> SearchChainResult:
    """Reapply cutoffs to cached full-scope scores without SQL or model calls."""
    if result.ranked_scope_images is None or not same_filter_criteria(result.evaluated_plan, plan):
        raise ValueError("Live strength adjustment requires the same evaluated criteria")
    raw = {(f.kind, f.value): images for f, images in result.filter_matches.items()}
    raw_matches = {f: raw[(f.kind, f.value)] for f in (*plan.refinement_include, *plan.negative_filters)}
    matches = {f: {im.id for im in threshold_matches(f, images)} for f, images in raw_matches.items()}
    reference_raw = result.reference_raw_matches
    if plan.reference == result.evaluated_plan.reference:
        reference = result.reference_matches
    else:
        if plan.has_refinements or not reference_raw:
            raise ValueError("Changing keyword strength requires a new candidate search")
        reference_raw = dict(zip(plan.reference, reference_raw.values()))
        reference = _reference_matches(plan, reference_raw)
    positive_ids, excluded_ids, all_keep_ids, refined = evaluate_plan_matches(
        plan, raw_matches, matches, {im.id for im in result.ranked_scope_images}, reference)
    updated = replace(result, images=[im for im in result.ranked_scope_images if im.id in positive_ids],
                   excluded_image_ids=frozenset(excluded_ids), filter_matches={**reference_raw, **raw_matches}, evaluated_plan=plan,
                   reference_matches=reference, refinement_matches=refined, reference_raw_matches=reference_raw,
                   all_keep_image_ids=all_keep_ids, condition_match_counts=_condition_match_counts(matches, reference, refined))
    return replace(updated, images=rank_phrase_results(updated.images, updated)) if reference else updated


def refresh_annotation_matches(result: SearchChainResult, annotated_ids: set[int]) -> SearchChainResult:
    """Refresh ink membership against the full cached scope without rerunning AI searches."""
    plan = result.evaluated_plan
    if plan is None or result.ranked_scope_images is None:
        raise ValueError("Annotation refresh requires a complete evaluated scope")
    raw = dict(result.filter_matches)
    for condition in (*plan.positive_filters, *plan.negative_filters):
        if condition.kind == "annotation":
            raw[condition] = tuple(im for im in result.ranked_scope_images if im.id in annotated_ids)
    return rethreshold_result(replace(result, filter_matches=raw), plan)


class FilterEngine:
    """Pure rule orchestration over a stable scope, with no Qt or UI state."""

    def __init__(self, store: MetadataStore, search_service: SearchService):
        self.store = store
        self.search_service = search_service

    def evaluate(
        self, plan: FilterPlan, base_images: Sequence[ImageItem], *,
        reference_scores: dict[SearchFilter, dict[int, float]] | None = None,
    ) -> SearchChainResult:
        base = list(base_images)
        original_base = base
        base_ids = {image.id for image in base}
        raw_cache: dict[tuple[str, object], list[ImageItem]] = {}
        raw_matches: dict[SearchFilter, tuple[ImageItem, ...]] = {}
        matches: dict[SearchFilter, set[int]] = {}
        stats: dict[str, int] = {}
        tags: dict[int, list[str]] | None = None

        def collect(condition: SearchFilter) -> None:
            nonlocal tags
            if condition in matches:
                return
            key = (condition.kind, condition.value)
            if key not in raw_cache:
                if not base_ids:
                    found = []
                elif condition.kind in {"semantic", "similar", "color"}:
                    kwargs = {"allowed_image_ids": base_ids}
                    if condition.kind == "semantic":
                        result = self.search_service.semantic_search(str(condition.value), **kwargs)
                    elif condition.kind == "similar":
                        result = self.search_service.similar_image_search(int(condition.value), **kwargs)
                    else:
                        result = self.search_service.color_search(condition.value, generate_missing_features=True, **kwargs)
                    found = [im for im in result.images if im.id in base_ids]
                    stats[condition.kind + "_searchable_count"] = result.searchable_count
                    stats[condition.kind + "_candidate_limit"] = result.candidate_limit
                    if condition.kind == "color":
                        stats["color_indexed_count"] = result.indexed_count
                elif condition.kind == "filename":
                    text = str(condition.value).strip().casefold()
                    found = [im for im in base if text in im.file_name.casefold()]
                elif condition.kind == "keyword":
                    if tags is None:
                        tags = self.store.image_tags_for_image_ids(list(base_ids))
                    text = str(condition.value).strip().casefold()
                    found = [im for im in base if any(text in value.casefold() for value in (im.file_name, im.file_path, im.note or "", *tags.get(im.id, [])))]
                elif condition.kind == "collection":
                    ids: set[int] = set()
                    for raw_id in str(condition.value).split(","):
                        if raw_id.strip().isdigit():
                            ids.update(self.store.image_ids_for_collection(int(raw_id)))
                    found = [im for im in base if im.id in ids]
                elif condition.kind == "tag":
                    mode, _, values = str(condition.value).partition(":")
                    tag_ids = [int(v) for v in values.split(",") if v.strip().isdigit()]
                    ids = self.store.image_ids_matching_tags(tag_ids, tag_match_mode="any" if mode == "any" else "all") if tag_ids else set()
                    found = [im for im in base if im.id in ids]
                elif condition.kind == "ai_vision":
                    field, _, value = str(condition.value).partition(":")
                    ids = self.store.image_ids_matching_ai_vision(field, value)
                    found = [im for im in base if im.id in ids]
                elif condition.kind == "annotation":
                    ids = self.store.image_ids_with_preview_annotations() if condition.value == "present" else set()
                    found = [im for im in base if im.id in ids]
                else:
                    found = [im for im in base if self._matches_metadata(im, condition)]
                raw_cache[key] = found
            found = raw_cache[key]
            raw_matches[condition] = tuple(found)
            matches[condition] = {im.id for im in threshold_matches(condition, found)}

        reference_raw = {}
        if reference_scores is None or tuple(reference_scores) != plan.reference:
            for condition in plan.reference:
                collect(condition)
            reference = _reference_matches(plan, raw_matches)
            reference_raw = raw_matches.copy()
        else:
            by_id = {image.id: image for image in base}
            reference = {condition: tuple(replace(by_id[image_id], score=score)
                                          for image_id, score in scores.items() if image_id in by_id)
                         for condition, scores in reference_scores.items()}

        if plan.reference:
            candidate_ids = {image.id for hits in reference.values() for image in hits}
            base = [image for image in base if image.id in candidate_ids]
            base_ids = candidate_ids
            # Even a refinement with the same text as a keyword has its own scope.
            raw_cache.clear()
            raw_matches.clear()
            matches.clear()
        for condition in (*plan.refinement_include, *plan.negative_filters):
            collect(condition)

        positive_ids, excluded_ids, all_keep_ids, refined = evaluate_plan_matches(
            plan, raw_matches, matches, base_ids, reference)
        joint_scores = {}
        ranked = original_base
        # Exclusion scores never replace positive ranking. Metadata-only filters
        # retain the base order, including an explicitly frozen result set.
        if not plan.reference:
            scored = [f for f in plan.positive_filters if f.kind in {'semantic', 'similar', 'color'}]
            include_groups = [group for group in plan.include if group.filters]
            query = joint_semantic_query(include_groups[0], plan.quick_include) if len(include_groups) == 1 else None
            if query and base_ids:
                found = self.search_service.semantic_search(query, allowed_image_ids=base_ids)
                joint_scores[query] = tuple(im for im in found.images if im.id in base_ids)
                jointly_ranked = sorted(joint_scores[query], key=lambda im: (-(im.score or 0), im.id))
                ranked_ids = {im.id for im in jointly_ranked}
                ranked = [*jointly_ranked, *(im for im in base if im.id not in ranked_ids)]
            elif len(set(scored)) > 1:
                ranked = balanced_rank(base, scored, raw_matches)
            elif scored:
                ranked_matches = raw_matches[scored[0]]
                scored_ids = {im.id for im in ranked_matches}
                ranked = [*ranked_matches, *(replace(im, score=None) for im in base if im.id not in scored_ids)]
        result = SearchChainResult(
            images=[im for im in ranked if im.id in positive_ids],
            excluded_image_ids=frozenset(excluded_ids),
            filters_applied=True,
            filter_matches={**reference_raw, **raw_matches},
            scope_count=len(original_base),
            evaluated_plan=plan,
            ranked_scope_images=tuple(ranked),
            reference_queries=tuple(str(f.value) for f in plan.reference),
            reference_matches=reference,
            refinement_matches=refined,
            reference_raw_matches=reference_raw,
            joint_semantic_scores=joint_scores,
            all_keep_image_ids=all_keep_ids,
            exact_name_matches=_exact_name_matches(base, plan.refinement_include),
            condition_match_counts=_condition_match_counts(matches, reference, refined),
            **stats,
        )
        return replace(result, images=rank_phrase_results(result.images, result)) if reference else result

    @staticmethod
    def _matches_metadata(image: ImageItem, condition: SearchFilter) -> bool:
        value = str(condition.value)
        if condition.kind == "file_type":
            if value == "media:image":
                return image.file_ext in SUPPORTED_IMAGE_EXTENSIONS
            if value == "media:video":
                return image.file_ext in SUPPORTED_VIDEO_EXTENSIONS
            return value.startswith("ext:") and image.file_ext == value[4:]
        if condition.kind == "status":
            return {"favorite": image.is_favorite, "unindexed": image.embedding_status != "ready", "missing": image.is_missing, "available": not image.is_missing}.get(value, False)
        if not image.width or not image.height:
            return False
        if condition.kind == "orientation":
            ratio = image.width / image.height
            return {"landscape": ratio > 1.08, "portrait": ratio < .92, "square": .92 <= ratio <= 1.08}.get(value, False)
        if condition.kind == "size":
            pixels = image.width * image.height
            return (value == "large" and pixels >= 2_000_000) or (value == "small" and pixels <= 500_000)
        return False
