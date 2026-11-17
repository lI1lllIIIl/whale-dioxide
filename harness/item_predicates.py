"""Minecraft 1.21.11 JSON item predicates with native codec/matcher semantics.

Python owns observed registry readiness and three-valued results. The pinned
vanilla JAR validates component codecs and runs component-specific predicates;
no independent approximation of native partial matching is maintained here.
"""
import copy
import json
import re

from .native_item_predicates import query

ID=re.compile(r'(?:[a-z0-9_.-]+:)?[a-z0-9_./-]+\Z')


def identifier(value):
    if not isinstance(value,str) or not ID.fullmatch(value):raise ValueError('Expected a registry ID')
    return value if ':' in value else 'minecraft:'+value


def native_identifier(value):
    result=query({},identifier=value)
    if result.get('valid') is not True:raise ValueError('Invalid native registry ID: '+result['error'])
    return result['identifier']


def _native_error(result):
    if result.get('valid') is True:return False
    if 'Missing tag:' in result.get('error',''):return True # Connected registry data is not bound in vanilla lookup.
    raise ValueError('Invalid native item predicate: '+result['error'])


def selector(value):
    if isinstance(value,list):return [identifier(item) for item in value]
    if isinstance(value,str) and value.startswith('#'):return '#'+identifier(value[1:])
    return identifier(value)


def _resolve_tags(value, observation, *, field=None, custom_data=False):
    """Resolve server-observed item/enchantment tags, including nested item predicates.

    Unknown tag sets defer matching. An empty alternative set lets the native
    codec validate the remaining shape without inventing registry membership.
    Arbitrary custom NBT strings are data and are never interpreted as selectors.
    """
    if isinstance(value,str) and value.startswith('#') and field in ('items','enchantments') and not custom_data:
        value='#'+native_identifier(value[1:]);table=observation.get('item_tags' if field=='items' else 'enchantment_tags')
        if not isinstance(table,dict):return [],True
        if value[1:] not in table:raise ValueError('Unknown registry tag: '+value)
        members=table[value[1:]]
        if not isinstance(members,list):return [],True
        return members,False
    if (isinstance(value,str) and value.startswith('#') and not custom_data
            and field in ('material','pattern','potions','song','instrument','blocks','types')):
        return value,True # No connected registry view for these tag types; never infer membership.
    if isinstance(value,dict):
        result={};unknown=False
        for key,item in value.items():
            resolved,pending=_resolve_tags(item,observation,field=key,
                custom_data=custom_data or key in ('minecraft:custom_data','custom_data'))
            result[key]=resolved;unknown=unknown or pending
        return result,unknown
    if isinstance(value,list):
        result=[];unknown=False
        for item in value:
            resolved,pending=_resolve_tags(item,observation,field=field,custom_data=custom_data)
            result.append(resolved);unknown=unknown or pending
        return result,unknown
    return copy.deepcopy(value),False


def validate_registry(predicate, observation):
    _resolve_tags(predicate,observation)


def _native_shape(predicate, observation):
    # Exact component equality compares decoded native values, including named
    # holder sets. Expanding a tag into a direct set here would change equality.
    value={key:copy.deepcopy(item) for key,item in predicate.items() if key!='items' and item is not None}
    pending=False
    if 'components' in value:
        _,pending=_resolve_tags(value['components'],observation)
    if 'predicates' in value:
        value['predicates'],partial_pending=_resolve_tags(value['predicates'],observation)
        pending=pending or partial_pending
    return value,pending


def validate(predicate):
    if not isinstance(predicate,dict) or set(predicate)-{'items','count','components','predicates'}:
        raise ValueError('Invalid native item predicate fields')
    try:json.dumps(predicate,allow_nan=False)
    except (TypeError,ValueError) as error:raise ValueError('Native predicate must contain finite JSON data') from error
    result=copy.deepcopy(predicate)
    if 'items' in result and not (isinstance(result['items'],str) and result['items'].startswith('#')):
        root=query(dict(items=result['items']))
        if not _native_error(root):
            if 'items' in root['normalized']:result['items']=root['normalized']['items']
            else:result.pop('items')
    for field in ('components','predicates'):
        if field not in result or result[field] is None:continue
        if not isinstance(result[field],dict):raise ValueError(field+' must be a component object')
        normalized={}
        for key,value in result[field].items():
            key=native_identifier(key)
            if key in normalized:raise ValueError('Duplicate component predicate')
            normalized[key]=value
        result[field]=normalized
    tag=None
    if isinstance(result.get('items'),str) and result['items'].startswith('#'):
        tag='#'+native_identifier(result['items'][1:])
        result['items']=tag
    shape,_=_native_shape(result,{})
    if 'items' in result:shape['items']=[] if tag is not None else result['items']
    for field in ('count','components','predicates'):
        if field in result and result[field] is None:shape[field]=None
    validation=query(shape)
    if _native_error(validation):return result
    canonical=validation['normalized']
    for field in ('items','count','components','predicates'):
        if field in result and result[field] is None and field not in canonical:result.pop(field)
    if 'items' in result and tag is None:result['items']=canonical['items']
    return result


def _select(wanted, name, tags):
    if isinstance(wanted,list):return name in wanted
    if wanted.startswith('#'):
        if not isinstance(tags,dict) or not isinstance(tags.get(wanted[1:]),list):return None
        return name in tags[wanted[1:]]
    return wanted==name


def matches(predicate, item, observation):
    selection=_select(predicate['items'],identifier(item['name']),observation.get('item_tags')) if predicate.get('items') is not None else True
    if selection is False:return False
    shape,pending=_native_shape(predicate,observation)
    machine=item.get('_predicate')
    item={**item,**machine} if isinstance(machine,dict) else item
    components=item.get('components')
    components=components if isinstance(components,dict) else {}
    known=set(item.get('known_components') or [])|set(components)
    complete=item.get('components_complete') is True
    unknown=set(item.get('unknown_components') or [])
    present=item.get('component_presence')
    existence_unknown=False
    # Native 1.21.11 empty component subpredicates check existence only. That
    # fact remains known even when the wire component's value is undecoded.
    for key,value in list(shape.get('predicates',{}).items()):
        if value!={}:continue
        exists=(key in present if isinstance(present,list) else
                key in components if key in known or complete and key not in unknown else None)
        if exists is False:return False
        existence_unknown=existence_unknown or exists is None
        del shape['predicates'][key]
    if not shape or set(shape)<= {'components','predicates'} and all(not value for value in shape.values()):
        return None if selection is None or pending or existence_unknown else True
    if pending:return None
    result=query(shape,components=components,known_components=sorted(known),components_complete=complete,
        unknown_components=sorted(unknown),count=item['count'])
    if _native_error(result):return None
    outcome=result.get('matches')
    if outcome is False:return False
    return None if outcome is None or selection is None or existence_unknown else True
