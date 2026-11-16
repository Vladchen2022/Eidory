from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal
from unicodedata import normalize

from PIL import ImageColor
from pydantic import Field
from typing_extensions import NotRequired, TypedDict

from eidory.core.ai_vision import (
    AI_CHARACTER_VISION_FIELD_VALUES, AI_VISION_FIELD_LABELS_EN, AI_VISION_FIELD_LABELS_ZH,
    AI_VISION_FIELD_VALUES, AI_VISION_LIGHTING_VALUES, AI_VISION_VALUE_ALIASES, AI_VISION_VALUE_LABELS_EN,
    AI_VISION_VALUE_LABELS_ZH, ai_vision_label,
)
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_filters import FilterGroup, FilterPlan, SearchFilter, format_color_hex, orientation_filter_label


class LibraryFilterError(ValueError):
    def __init__(self, chinese: str, english: str):
        super().__init__(chinese)
        self.english = english


ConditionKind = Literal['semantic', 'color', 'folder', 'tag', 'orientation', 'ai_scene', 'ai_character']
MatchMode = Literal['all', 'any']


class FilterCondition(TypedDict):
    kind: ConditionKind
    value: Annotated[str, Field(min_length=1, max_length=500)]
    field: NotRequired[Annotated[str, Field(max_length=60)] | None]
    strength: NotRequired[Annotated[int, Field(strict=True, ge=0, le=100)] | None]


class FilterRequestGroup(TypedDict):
    match_mode: MatchMode
    conditions: Annotated[list[FilterCondition], Field(min_length=1, max_length=12)]


class FilterRequest(TypedDict):
    keep: NotRequired[Annotated[list[FilterRequestGroup], Field(max_length=6)]]
    exclude: NotRequired[Annotated[list[FilterRequestGroup], Field(max_length=6)]]


class AppliedCondition(TypedDict):
    kind: str
    value: str
    field: str | None
    strength: int | None
    label: str
    label_en: str


class AppliedGroup(TypedDict):
    match_mode: MatchMode
    conditions: list[AppliedCondition]


class AppliedFilters(TypedDict):
    keep: list[AppliedGroup]
    exclude: list[AppliedGroup]


@dataclass(frozen=True)
class LibraryFolder:
    id: int
    path: tuple[str, ...]

    @property
    def label(self) -> str:
        return ' / '.join(self.path)


@dataclass(frozen=True)
class ResolvedCondition:
    condition: SearchFilter
    applied: AppliedCondition


@dataclass(frozen=True)
class ResolvedFilters:
    plan: FilterPlan
    applied: AppliedFilters


NAMED_COLORS = {
    '冷蓝': '#315F87', '深蓝': '#183C70', '浅蓝': '#8AB8E8', '蓝': '#356DB1',
    '红': '#CC3838', '橙': '#DB782F', '黄': '#E2BA42', '绿': '#45834C', '墨绿': '#205241',
    '青': '#36A5AA', '紫': '#8250A0', '粉': '#D780A0', '棕': '#885439', '米白': '#F3E7D4',
    '黑': '#101010', '白': '#F7F7F7', '灰': '#808080',
}

SCENE_FIELDS = {**AI_VISION_FIELD_VALUES, 'lighting': AI_VISION_LIGHTING_VALUES}
VISION_FIELDS = {'ai_scene': SCENE_FIELDS, 'ai_character': AI_CHARACTER_VISION_FIELD_VALUES}
ORIENTATIONS = {'landscape': 'landscape', 'portrait': 'portrait', 'square': 'square',
                '横图': 'landscape', '竖图': 'portrait', '近似方图': 'square', '方图': 'square'}


def lookup_key(text: str) -> str:
    return normalize('NFC', text.strip()).casefold()


def searchable_folders(store: MetadataStore, excluded_ids: Sequence[int]) -> list[LibraryFolder]:
    paths = store.collection_export_paths()
    hidden_paths = {parts for folder, parts in paths if folder.id in excluded_ids}
    return [LibraryFolder(folder.id, parts) for folder, parts in paths
            if not any(parts[:length] in hidden_paths for length in range(1, len(parts) + 1))]


def applied_condition(kind: str, value: str, label: str, label_en: str,
                      *, field: str | None = None, strength: int | None = None) -> AppliedCondition:
    return {'kind': kind, 'value': value, 'label': label, 'label_en': label_en, 'field': field, 'strength': strength}


class LibraryFilterResolver:
    def __init__(self, store: MetadataStore, excluded_ids: Sequence[int]):
        self.store = store
        self.excluded_ids = excluded_ids

    @cached_property
    def folders(self) -> list[LibraryFolder]:
        return searchable_folders(self.store, self.excluded_ids)

    @cached_property
    def tags(self):
        return self.store.list_tags()

    def folder(self, name: str) -> LibraryFolder:
        parts = tuple(lookup_key(part) for part in name.split('/') if part.strip())
        names_only = len(parts) == 1 and not name.startswith('/')
        matches = [folder for folder in self.folders if parts and (tuple(map(lookup_key, folder.path)) == parts
                   or names_only and lookup_key(folder.path[-1]) == parts[0])]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            examples = '、'.join('/' + folder.label if len(folder.path) == 1 else folder.label for folder in matches[:3])
            raise LibraryFilterError(f'有同名文件夹，请告诉我完整路径，例如 {examples}。',
                                     f'More than one folder has that name. Specify a full logical path, e.g. {examples}.')
        raise LibraryFilterError(f'找不到可搜索的文件夹「{name}」，请核对名称。',
                                 f'Could not find a searchable folder named “{name}”.')

    def _condition(self, spec: FilterCondition) -> ResolvedCondition:
        kind, value = spec['kind'], spec['value'].strip()
        field, strength = (spec.get('field') or '').strip() or None, spec.get('strength')
        if not value:
            raise LibraryFilterError('筛选条件不能为空。', 'A search condition cannot be blank.')
        if field is not None and kind not in VISION_FIELDS:
            raise LibraryFilterError('只有 AI 标签条件使用字段名。', 'Only AI label filters accept a field name.')
        if kind in ('semantic', 'color'):
            strength = strength if strength is not None else 50
        elif strength is not None:
            raise LibraryFilterError('只有语义和颜色条件支持匹配强度。', 'Only semantic and color filters accept a strength.')

        if kind == 'semantic':
            condition = SearchFilter(kind, value, strength)
            label, label_en = f'画面内容 › {value}', f'Visual content › {value}'
        elif kind == 'color':
            try:
                rgb = ImageColor.getcolor(NAMED_COLORS.get(value.removesuffix('色'), value), 'RGB')
            except ValueError as exc:
                raise LibraryFilterError(f'颜色「{value}」无法识别，请指定颜色或 #RRGGBB。',
                                         f'Color “{value}” is unknown. Specify a color name or #RRGGBB.') from exc
            condition = SearchFilter(kind, rgb, strength)
            value = format_color_hex(rgb)
            label, label_en = f'画面颜色 › {value}', f'Image color › {value}'
        elif kind == 'folder':
            folder = self.folder(value)
            condition = SearchFilter('collection', str(folder.id))
            value = folder.label
            label, label_en = f'文件夹 › {value}', f'Folder › {value}'
        elif kind == 'tag':
            matches = [tag for tag in self.tags if lookup_key(tag.tag_name) == lookup_key(value)]
            if len(matches) != 1:
                raise LibraryFilterError(f'无法确定用户标签「{value}」，请核对图库中的标签名。',
                                         f'Could not resolve user tag “{value}”. Use its exact name in the library.')
            tag = matches[0]
            condition = SearchFilter(kind, f'all:{tag.id}')
            value = tag.tag_name
            label, label_en = f'用户标签 › {value}', f'User tag › {value}'
        elif kind == 'orientation':
            direction = ORIENTATIONS.get(lookup_key(value))
            if direction is None:
                raise LibraryFilterError('请选择横图、竖图或近似方图。', 'Use landscape, portrait or square.')
            value = direction
            condition = SearchFilter(kind, value)
            label, label_en = f'方向 › {orientation_filter_label(value)}', f'Orientation › {value}'
        else:
            field, value = self._vision_value(kind, field, value)
            condition = SearchFilter('ai_vision', f'{field}:{value}')
            prefix = 'AI 场景标签' if kind == 'ai_scene' else 'AI 角色标签'
            prefix_en = 'AI scene tag' if kind == 'ai_scene' else 'AI character tag'
            label = f'{prefix} › {ai_vision_label(field, value)}'
            label_en = f'{prefix_en} › {ai_vision_label(field, value, language="en")}'
        return ResolvedCondition(condition, applied_condition(kind, value, label, label_en, field=field, strength=strength))

    @staticmethod
    def _vision_value(kind: str, field: str | None, value: str) -> tuple[str, str]:
        wanted_field = lookup_key(field or '')
        wanted_value = lookup_key(value)
        matches = []
        for field_key, values in VISION_FIELDS[kind].items():
            names = {field_key, lookup_key(AI_VISION_FIELD_LABELS_ZH[field_key]), lookup_key(AI_VISION_FIELD_LABELS_EN[field_key])}
            if wanted_field and wanted_field not in names:
                continue
            canonical = AI_VISION_VALUE_ALIASES.get(field_key, {}).get(wanted_value, wanted_value)
            for value_key in values:
                labels = {value_key, lookup_key(AI_VISION_VALUE_LABELS_ZH[value_key]), lookup_key(AI_VISION_VALUE_LABELS_EN[value_key])}
                if wanted_value in labels or canonical == value_key:
                    matches.append((field_key, value_key))
        if len(matches) == 1:
            return matches[0]
        if matches:
            fields = '、'.join(AI_VISION_FIELD_LABELS_ZH[key] for key, _ in matches)
            fields_en = ', '.join(AI_VISION_FIELD_LABELS_EN[key] for key, _ in matches)
            raise LibraryFilterError(f'「{value}」可用于多个 AI 标签字段，请指定 {fields} 中的一项。',
                                     f'“{value}” is ambiguous. Specify one of these fields: {fields_en}.')
        label = ' '.join(part for part in (field, value) if part)
        raise LibraryFilterError(f'AI 标签「{label}」不在筛选列表中，请核对字段和值。',
                                 f'AI label “{label}” is unsupported. Check the field and value.')

    def resolve(
        self, request: FilterRequest, *, require: Sequence[FilterCondition] = (),
        exclude: Sequence[FilterCondition] = (), similar: tuple[int, str] | None = None,
    ) -> ResolvedFilters:
        keep_groups, exclude_groups = request.get('keep', []), request.get('exclude', [])
        size = sum(len(group['conditions']) for group in (*keep_groups, *exclude_groups)) + len(require) + len(exclude)
        if size > 16:
            raise LibraryFilterError('每次最多组合 16 个筛选条件。', 'Use up to 16 filter conditions per search.')
        required = [self._condition(condition) for condition in require]
        if similar is not None:
            image_id, name = similar
            required.append(ResolvedCondition(SearchFilter('similar', image_id, 0),
                            applied_condition('similar', name, f'参考图片 › {name}', f'Reference image › {name}')))

        def groups(specs):
            return [(group['match_mode'], [self._condition(condition) for condition in group['conditions']]) for group in specs]

        keep = groups(keep_groups)
        rejected = groups(exclude_groups)
        rejected.extend(('all', [self._condition(condition)]) for condition in exclude)
        if required:
            if not keep:
                keep = [('all', required)]
            else:
                keep = [('all', [*required, *items]) for mode, rules in keep
                        for items in ([rules] if mode == 'all' else ([rule] for rule in rules))]

        def plan_groups(values):
            return tuple(FilterGroup(tuple(rule.condition for rule in rules), mode) for mode, rules in values)

        def applied_groups(values):
            return [{'match_mode': mode, 'conditions': [rule.applied for rule in rules]} for mode, rules in values]

        return ResolvedFilters(FilterPlan(plan_groups(keep), plan_groups(rejected)),
                               {'keep': applied_groups(keep), 'exclude': applied_groups(rejected)})
