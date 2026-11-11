import json
import re
from dataclasses import dataclass
from hashlib import sha256

from eidory.core.creative_entries import name_key, search_names
from eidory.core.creative_templates import creative_node_template, template_search_query, CREATIVE_TEMPLATES


def target_signature(node, entries):
    data = (node.search_query, node.note) if entries is None else (entries.get('base_query', ''), entries.get('base_note', ''), [(r['id'], r['name'], r['enabled']) for r in entries['rows']])
    return sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def initial_targets(node, entries, path=''):
    template = creative_node_template(node.title, path)
    hints = [n.note for t in CREATIVE_TEMPLATES for n in t.root.children]
    def placeholder(value):
        return any(hint and hint in value for hint in hints) or (template and value == template_search_query(template.title, template.note))
    if entries is None:
        query = node.search_query or node.note
        if placeholder(query) and node.note and not placeholder(node.note):
            query = node.note[:180]
        return [{'id': 'core', 'name': node.title, 'query': query, 'enabled': True, '_source_enabled': True, 'kind': '核心目标'}]
    rows = [{'id': r['id'], 'name': r['name'], 'query': r['name'], 'enabled': r['enabled'], '_source_enabled': r['enabled'], 'kind': '参考条目'} for r in entries['rows']]
    base = entries.get('base_query', '').strip()
    if not base or placeholder(base):
        # Editing the note does not overwrite the default template query. Fall
        # back to the user's note instead of discarding their core subject.
        base = entries.get('base_note', '').strip().split('\n')[0]
        if placeholder(base):
            base = ''
    if base and base not in search_names(entries):
        enabled = bool(search_names(entries))
        rows.insert(0, {'id': 'core', 'name': '原有核心内容', 'query': base[:180], 'enabled': enabled, '_source_enabled': enabled, 'kind': '核心目标'})
    return rows


MAX_SEARCH_PHRASES = 8

_SPATIAL_ROLES = {'地点', '地点类型', '空间功能', '建筑与布局', '地形与尺度', '地貌结构', '建筑群轮廓'}
_CAMERA_ROLE = re.compile(r'构图|镜头|分镜|视角|composition|camera|storyboard|framing|viewpoint', re.I)
_CAMERA_DIRECTION = re.compile(
    r'广角|长焦|鱼眼|景深|景别|镜头下|镜头语言|构图|俯拍|仰拍|俯视|仰视|机位|微距|特写|虚化|取景|畸变|'
    r'(?:高|低)角度|画面(?:中心|边缘)|\b(?:wide[- ]angle|fish[- ]?eye|telephoto|close[- ]?up|'
    r'low[- ]angle|high[- ]angle|depth of field|framing|composition|camera angle|bokeh|macro shot)\b', re.I)


def search_phrase_node_scope(title, path=''):
    template = creative_node_template(title, path)
    role = template.title if template else title
    scope = template.note if template else f'只检索「{title}」本身可见的内容。'
    if is_spatial_phrase_role(role):
        scope += ('只找具体场所、地貌、建筑结构、入口、分区、空间用途与环境状态。'
                  '关键词的主体必须是场所、空间区域或实际划分空间的建筑构件。'
                  '固定设施只能辅助说明空间，不能单独列家具、管线设备、装饰、磨损细节、人物或灯光效果。'
                  '不要把相邻的其他房间当主体。'
                  '例如旧实验室可以搜「地下实验室的双层设备区」「玻璃隔断的实验室走廊」，'
                  '不能搜「广角畸变」「低机位拍台灯」或与实验室无关的客厅。')
    if not _CAMERA_ROLE.search(role):
        scope += '镜头、机位、取景和画面布局属于构图节点，此处禁止生成这些词。'
    return role, scope


def is_spatial_phrase_role(role):
    return role in _SPATIAL_ROLES or role.casefold() in {'location', 'place', 'setting'}


def search_phrase_fits_role(phrase, role):
    return bool(_CAMERA_ROLE.search(role)) or not _CAMERA_DIRECTION.search(phrase)


def search_target_payload(options):
    try:
        saved = json.loads(options.get('search_targets_json', ''))
    except (ValueError, TypeError):
        return {}
    return saved if isinstance(saved, dict) else {}


def clean_search_phrases(values):
    phrases = {}
    if isinstance(values, list):
        for value in values:
            if isinstance(value, str):
                phrase = ' '.join(value.split())[:100].strip()
                key = name_key(phrase)
                if key:
                    phrases.setdefault(key, phrase)
                    if len(phrases) == MAX_SEARCH_PHRASES:
                        break
    return list(phrases.values())


def node_search_phrases(options):
    data = search_target_payload(options).get('phrases')
    if not isinstance(data, dict):
        return [], set()
    removed = data.get('removed')
    return (clean_search_phrases(data.get('values')),
            {key for key in removed if isinstance(key, str)} if isinstance(removed, list) else set())


def default_search_overview(note):
    """Take a visible subject from the start of an authored concept."""
    first = re.split(r'[，。；：！？\n,;:!?]|\.(?=\s|$)', note.strip(), maxsplit=1)[0].strip()
    first = re.sub(r'^一[间座处片栋幢个艘台辆幅名位只件对所条把]|^(?:an?|the)\s+', '', first, flags=re.I)
    return first.strip()[:60]


@dataclass(frozen=True)
class NodePhraseState:
    primary: str
    fixed: str
    details: tuple[str, ...]
    removed: frozenset[str]
    manual: frozenset[str]
    inactive: frozenset[str] = frozenset()

    @property
    def queries(self):
        return ([self.primary] if self.primary else []) + [
            phrase for phrase in self.details if phrase not in self.inactive]


def node_phrase_state(options, note, *, fallback='', role='', base_query=''):
    values, removed = node_search_phrases(options)
    data = search_target_payload(options).get('phrases')
    data = data if isinstance(data, dict) else {}
    fixed = next(iter(clean_search_phrases([data.get('primary')])), '')
    raw_manual = data.get('manual')
    manual = frozenset(value for value in raw_manual if isinstance(value, str)) if isinstance(raw_manual, list) else frozenset()
    authored = default_search_overview(note)
    origin = data.get('primary_origin')
    # Initial AI drafts saved the same term in both fields before tracking the
    # origin. Keep explicitly edited terms, and ground automatic place terms
    # in the actual description rather than a stale or conflicting summary.
    automatic = origin == 'ai' or (not origin and fixed and fixed == base_query)
    if automatic and is_spatial_phrase_role(role) and authored and search_phrase_fits_role(authored, role):
        primary = authored
    else:
        primary = fixed or authored or (fallback if values else '')
    details = tuple(value for value in values if name_key(value) != name_key(primary))
    inactive = frozenset(phrase for phrase in details if role and name_key(phrase) not in manual
                         and not search_phrase_fits_role(phrase, role))
    return NodePhraseState(
        primary, fixed, details, frozenset(removed), manual, inactive,
    )


def resolved_targets(node, entries, options, path=''):
    fresh = initial_targets(node, entries, path)
    saved = search_target_payload(options)
    if not isinstance(saved.get('rows'), list):
        return fresh
    if any(not isinstance(r, dict) or not all(isinstance(r.get(k), str) for k in ('id', 'name', 'query', 'kind')) or not isinstance(r.get('enabled'), bool) for r in saved['rows']):
        return fresh
    if saved.get('signature') == target_signature(node, entries):
        return saved['rows']
    by_id = {r['id']: r for r in saved['rows']}
    for row in fresh:
        previous = by_id.get(row['id'])
        if previous and previous['name'] == row['name']:
            row['query'] = previous['query']
            # Preserve independent search choices unless this source row's
            # checkbox actually changed. Unrelated edits must not re-enable it.
            if row['_source_enabled'] == previous.get('_source_enabled', previous['enabled']):
                row['enabled'] = previous['enabled']
    fresh.extend(r for r in saved['rows'] if r['kind'] == '手动目标')
    return fresh
