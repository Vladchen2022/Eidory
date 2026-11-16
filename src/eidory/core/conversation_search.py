from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import TypeAdapter

from eidory.core.library_filters import AppliedFilters, FilterCondition, FilterRequest, LibraryFilterError, LibraryFilterResolver
from eidory.core.library_search import (
    evaluate_library_filters, refresh_ranked_images, search_exclusions, visible_library_images,
)
from eidory.core.metadata_store import MetadataStore
from eidory.core.search_service import SearchService
from eidory.models import ImageItem


SearchAction = Literal['search', 'refine', 'similar', 'clarify']
SearchScope = Literal['current', 'all', 'folder']
Orientation = Literal['landscape', 'portrait', 'square']


ConversationSearchError = LibraryFilterError


@dataclass(frozen=True)
class SearchCommand:
    action: SearchAction
    scope: SearchScope = 'current'
    folder: str = ''
    include: str = ''
    exclude: str = ''
    orientation: Orientation | None = None
    limit: int | None = None
    message: str = ''
    filters: FilterRequest | None = None


@dataclass(frozen=True)
class LibraryScope:
    label: str
    collection_id: int | None = None
    folder_path_prefix: str | None = None
    virtual_filter: str | None = None

    def parameters(self) -> dict:
        return {'collection_id': self.collection_id, 'folder_path_prefix': self.folder_path_prefix,
                'virtual_filter': self.virtual_filter}


@dataclass(frozen=True)
class SearchTurn:
    command: SearchCommand
    scope: LibraryScope
    images: list[ImageItem]
    base_count: int | None = None
    applied_filters: AppliedFilters | None = None

    def model_context(self) -> dict:
        return {'scope': self.scope.label, 'result_count': len(self.images), 'include': self.command.include,
                'exclude': self.command.exclude, 'orientation': self.command.orientation,
                'applied_filters': self.applied_filters}


FILTER_REQUEST_ADAPTER = TypeAdapter(FilterRequest)
FILTER_REQUEST_SCHEMA = FILTER_REQUEST_ADAPTER.json_schema()
FILTER_DEFINITIONS = FILTER_REQUEST_SCHEMA.pop('$defs', {})
COMMAND_SCHEMA = {
    'type': 'json_schema',
    'json_schema': {'name': 'eidory_search_command', 'strict': True, 'schema': {
        'type': 'object', 'additionalProperties': False, '$defs': FILTER_DEFINITIONS,
        'required': ['action', 'scope', 'folder', 'filters', 'limit', 'message'],
        'properties': {
            'action': {'enum': ['search', 'refine', 'similar', 'clarify']},
            'scope': {'enum': ['current', 'all', 'folder']},
            'folder': {'type': 'string'}, 'filters': FILTER_REQUEST_SCHEMA,
            'limit': {'type': 'integer', 'minimum': 0, 'maximum': 30},
            'message': {'type': 'string'},
        },
    }},
}

COMMAND_PROMPT = """你负责把 Eidory 找图请求转成 JSON。软件实际查图库。action=search 新搜索或明确换范围，refine 在上一批里继续筛，similar 以当前选中图片找相似图，clarify 需要澄清或不是找图。
用户说“刚才那批”“上次结果”并继续筛时用 refine，新的文件夹限制写进 filters；用户明确扩大范围时用 search。没有上一批时，“只要横图”等条件可直接 search。普通“找相似图”用 similar 加空 filters；额外限制才写入 filters。
scope=current 当前文件夹，all 全部图库，folder 为指定搜索范围，folder 字段完整保留用户的逻辑路径。OR 文件夹或排除文件夹用 filters 里的 folder 类型。limit 未指定填 0，范围 1 到 30。message 只供 clarify，使用界面语言。
filters 形如 {"keep":[{"match_mode":"all","conditions":[{"kind":"semantic","value":"战斗场景中的士兵"},{"kind":"orientation","value":"landscape"}]}],"exclude":[{"match_mode":"all","conditions":[{"kind":"semantic","value":"单人肖像"}]}]}。组内 all 表示全部满足，any 表示满足任意一个；同一侧多个组之间是 OR。“要 A，同时 B 或 C”写成两个保留组 [A,B]、[A,C]。“排除 A 和 B”通常用一个 any 排除组；只有用户说“只排除同时满足 A 和 B 的图”时才用 all。否定词不要写入 value。
七种 kind：
- semantic 写可见画面内容。同一画面里的主体和动作合成一条语义，例如“战斗场景中的士兵”，不要按词拆开。标签目录外的职位或物体留在语义里。
- color 仅用于全图色调，如冷蓝、深蓝、红色，或 #RRGGBB；罕见色名可用 RGB 十六进制值；特定物体的颜色仍用 semantic。
- folder 是图库逻辑文件夹，tag 是用户标签，保留名字原文。“带『逆光』用户标签”用 tag；“AI 光照标签逆光”用 ai_scene。
- orientation 的 value 为 landscape 横图、portrait 竖图、square 方图。
- ai_scene 用 field 和 value 从场景目录选。明确要求夜晚、下雨等已有场景标签时使用精确字段，例如 time_of_day/night。一般复合内容如“夜战”可写语义；若明确要求夜晚标签且有战斗场景，就拆成两项。
- ai_character 只包括性别和年龄段，青年用 character_age_group/young_adult。士兵、护士等角色职业属于 semantic。
semantic 和 color 有可选 strength（0 到 100，默认 50）；用户未指定强度则省略。其余条件省略 strength。AI 条件填写 field；其余种类省略 field。筛选可以只包含标签、方向等，语义不是必填。
上次请求和已有条件是上下文。根据本轮意图保留应保留的约束，refine 只提交要增加的筛选。不要生成图片或修改图库。只返回 JSON。
“找室内或夜晚的图，排除『创作参考』文件夹和竖图”的 filters 如下，两种排除分别生效：
{"keep":[{"match_mode":"any","conditions":[{"kind":"ai_scene","field":"scene_location","value":"indoor"},{"kind":"ai_scene","field":"time_of_day","value":"night"}]}],"exclude":[{"match_mode":"any","conditions":[{"kind":"folder","value":"创作参考"},{"kind":"orientation","value":"portrait"}]}]}
“只排除同时满足竖图和夜晚的图片，其他都留着”只有排除条件，filters 如下：
{"keep":[],"exclude":[{"match_mode":"all","conditions":[{"kind":"orientation","value":"portrait"},{"kind":"ai_scene","field":"time_of_day","value":"night"}]}]}"""


def parse_command(payload: dict[str, object]) -> SearchCommand:
    action = payload.get('action')
    scope = payload.get('scope', 'current')
    orientation = payload.get('orientation', 'any')
    limit = payload.get('limit', 0)
    if (action not in ('search', 'refine', 'similar', 'clarify')
            or scope not in ('current', 'all', 'folder')
            or orientation not in ('landscape', 'portrait', 'square', 'any', None)
            or type(limit) is not int or not 0 <= limit <= 30):
        raise ValueError('Invalid search command')

    def field(name: str) -> str:
        value = payload.get(name, '')
        if not isinstance(value, str) or len(value) > 500:
            raise ValueError(f'Invalid search field {name}')
        return value.strip()

    filters = FILTER_REQUEST_ADAPTER.validate_python(payload['filters']) if 'filters' in payload else None
    return SearchCommand(action, scope, field('folder'), field('include'), field('exclude'),
                         None if orientation == 'any' else orientation, limit or None, field('message'), filters)


def run_command(
    store: MetadataStore, search: SearchService, command: SearchCommand, *, current_scope: LibraryScope,
    all_scope: LibraryScope, previous: SearchTurn | None, selected: tuple[int, ...],
) -> SearchTurn:
    exclusions = search_exclusions(store)
    resolver = LibraryFilterResolver(store, exclusions['excluded_collection_ids'])
    required: list[FilterCondition] = []
    rejected: list[FilterCondition] = []
    # Retain the plain-text behavior of the offline fallback and older model responses.
    if command.include:
        required.append({'kind': 'semantic', 'value': command.include,
                         'strength': 0 if command.action == 'search' and command.filters is None else 50})
    if command.exclude:
        rejected.append({'kind': 'semantic', 'value': command.exclude, 'strength': 80})
    if command.orientation:
        required.append({'kind': 'orientation', 'value': command.orientation})
    scope = current_scope
    base = None
    if command.action == 'refine':
        if previous is None:
            raise ConversationSearchError('请先找一批图，再继续筛选。', 'Search for a batch before refining it.')
        scope = previous.scope
        base = refresh_ranked_images(store, previous.images, **exclusions)
        if command.scope == 'folder' and command.folder:
            required.append({'kind': 'folder', 'value': command.folder})
    elif command.scope == 'all':
        scope = all_scope
    elif command.scope == 'folder':
        folder = resolver.folder(command.folder)
        scope = LibraryScope(folder.label, collection_id=folder.id)

    similar = None
    if command.action == 'similar':
        if len(selected) != 1:
            raise ConversationSearchError('请先在图片墙选中一张图片。', 'Select exactly one image in the image wall first.')
        source = visible_library_images(store, list(selected), **exclusions)
        if not source:
            raise ConversationSearchError('选中的图片已不可用。', 'The selected image is unavailable.')
        if search.image_embedding(source[0].id) is None:
            raise ConversationSearchError('选中的图片还没有可用的语义向量。', 'The selected image has no vector in the active index.')
        similar = (source[0].id, source[0].file_name)

    resolved = resolver.resolve(command.filters or {}, require=required, exclude=rejected, similar=similar)
    if not resolved.plan.has_conditions and not (command.action == 'refine' and command.limit or command.scope == 'folder'):
        if command.action == 'refine':
            raise ConversationSearchError('你想从上一批里保留或排除什么？', 'What should be kept or excluded from the last batch?')
        raise ConversationSearchError('你想找什么样的图片？', 'Describe what you want to find.')
    images, _ = evaluate_library_filters(store, search, resolved.plan, base=base, **scope.parameters(), **exclusions)
    limit = command.limit if base is not None else command.limit or 12
    return SearchTurn(command, scope, images[:limit], base_count=len(previous.images) if base is not None else None,
                      applied_filters=resolved.applied)
