"""Bounded, session-private facts from actual tool feedback; no model/oracle summaries."""
from contextvars import ContextVar
import copy
import json
import math
from .entity_observation import summarize_entities
from .presentation import compact_data, redundant_fields, model_data

CONTEXT_VERSION = 'private-facts-navigation-feedback-v5'
request_history = ContextVar('request_history', default=(0, ()))
RUNTIME_FIELDS = {'observed_at', 'started_at', 'elapsed_ms', 'call_id', 'tick'}
READ_ONLY = {'observe', 'inspect_inventory', 'inspect_block', 'inspect_container', 'find_blocks', 'query_recipe', 'read_skill', 'switch_mode', 'activate_think'}


def clean(value):
    if isinstance(value, dict):
        value = summarize_entities(model_data(value))
        return redundant_fields({k: clean(v) for k, v in value.items() if k not in RUNTIME_FIELDS})
    if isinstance(value, list):
        return [clean(v) for v in value]
    return compact_data(value)


def collection_warning_facts(warnings):
    if len(json.dumps(warnings)) <= 2048:
        return {'warnings': warnings}
    # In compact memory keep a location for each distinct warning even when
    # many blocks border the same lava pool. The tool result has every cell.
    first = {}
    for warning in warnings:
        first.setdefault(warning['message'], warning)
    return {'warnings': list(first.values()), 'other_warning_locations': len(warnings) - len(first)}


def compact_collection_feedback(payload):
    # The game and harness logs retain the full per-candidate navigation
    # samples. History needs each target, its outcome and any partial effects.
    for result in ((payload.get('data') or {}).get('result'),
                   (payload.get('error') or {}).get('details')):
        if not isinstance(result, dict):
            continue
        for candidate in result.get('candidate_failures', []):
            details = {key: value for key, value in candidate.pop('details', {}).items()
                       if key in ('dug', 'gained', 'incomplete_stage', 'timeout_kind', 'action_status')}
            if details:
                candidate['details'] = details


def compact_turn(turn, fresh_observation=True):
    result = copy.deepcopy(turn)
    for message in result:
        if message.get('role') == 'assistant' and message.get('tool_calls'):
            # Native reasoning providers need the complete assistant message
            # beside every retained tool result, including reasoning_content.
            if 'reasoning_content' not in message:
                message['content'] = None
            continue
        if message.get('role') not in ('user', 'tool'):
            continue
        try: payload = json.loads(message.get('content') or '')
        except (ValueError, TypeError): continue
        if not isinstance(payload, dict): continue
        if fresh_observation and message['role'] == 'user':
            if 'goal' in payload and 'state' in payload:
                payload = {'goal': payload['goal']}
            elif payload.get('kind') == 'observation':
                payload = {'kind': 'observation', 'superseded_by_current_state': True}
        elif message['role'] == 'tool':
            if payload.get('tool') == 'collect_blocks':
                compact_collection_feedback(payload)
            if isinstance(payload.get('data'), dict):
                if 'result' in payload['data']:
                    payload['data'] = {'result': payload['data']['result']}
                if fresh_observation and payload.get('tool') in ('observe', 'inspect_inventory'):
                    payload['data'] = {'observation_in_current_state': True}
            # Wave-39G: Strip stale full final_inventory & micro-steps from historical skill_* tool results
            # (live state.inventory is always provided in the current observation!).
            if fresh_observation and str(payload.get('tool') or '').startswith('skill_'):
                for _res_blk in ((payload.get('data') or {}).get('result'), (payload.get('error') or {}).get('details')):
                    if isinstance(_res_blk, dict):
                        _res_blk.pop('final_inventory', None)
                        _res_blk.pop('steps', None)
        message['content'] = json.dumps(clean(payload), ensure_ascii=False, separators=(',', ':'))
    return result


def canonical_calls(messages):
    """Keep native tool associations while removing random historical UUIDs."""
    result = copy.deepcopy(messages)
    ids = {}
    for message in result:
        for call in message.get('tool_calls') or []:
            identity = call.get('id')
            if identity is not None:
                ids.setdefault(identity, 'history_'+str(len(ids)))
                call['id'] = ids[identity]
        if message.get('tool_call_id') in ids:
            message['tool_call_id'] = ids[message['tool_call_id']]
    return result


class ContextMemory:
    """Last-observed container contents and bounded action evidence, never task truth."""
    def __init__(self):
        self.containers = {}
        self.effects = []
        self.failures = []
        self.index = 0
        self.evicted_containers = 0
        self.dimension = None

    def snapshot(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def restore(cls, value):
        memory = cls()
        if not isinstance(value, dict) or set(value) != set(memory.__dict__):
            raise ValueError('Incompatible context memory snapshot')
        memory.__dict__.update(copy.deepcopy(value))
        return memory

    def observe(self, state):
        if not isinstance(state, dict): return
        dimension = state.get('dimension')
        if dimension is not None and self.dimension is not None and dimension != self.dimension:
            self.invalidate('dimension_changed')
            self.containers.clear()
        if dimension is not None: self.dimension = dimension
        if state.get('connected') is False:
            self.invalidate('disconnected')

    def invalidate(self, reason, position=None):
        key = self._position(position) if position is not None else None
        for k, item in self.containers.items():
            if key is None or key == k:
                # Preserve the location, not stale keys/counts that could be copied.
                item.pop('slots', None)
                item.pop('sections', None)
                item.update(requires_inspection=True, invalidated_by=reason)

    @staticmethod
    def _position(position):
        if not isinstance(position, dict) or set(position) != {'x', 'y', 'z'}:
            return None
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in position.values()): return None
        return json.dumps(position, sort_keys=True, separators=(',', ':'))

    def record(self, result, arguments=None):
        if not isinstance(result, dict) or not result.get('tool'): return
        self.index += 1
        tool = result['tool']
        args = clean(arguments) if isinstance(arguments, dict) else {}
        if len(json.dumps(args)) > 2048: args = {'omitted_for_budget': True}
        data = result.get('data') or {}
        value = data.get('result') if isinstance(data, dict) else None
        position = (value or {}).get('position') if isinstance(value, dict) else None
        position = position or args.get('position') or args.get('furnace_position')
        key = self._position(position)
        succeeded = result.get('status') == 'succeeded'
        dimension = ({'_coordinate_dimension': result['_coordinate_dimension']}
                     if '_coordinate_dimension' in result else {})
        if tool in ('inspect_container', 'transfer_container_item') and key is not None:
            if succeeded and isinstance(value, dict) and (
                    isinstance(value.get('slots'), list) or isinstance(value.get('sections'), dict)):
                snapshot = {'position': clean(position), 'observed_action': self.index,
                            'requires_inspection': False, 'semantics': 'last_observed', **dimension}
                if 'sections' in value:
                    snapshot['sections'] = clean(value['sections'])
                else:
                    snapshot['slots'] = clean([s for s in value['slots'] if s.get('item') is not None])
                if 'slot_count' in value: snapshot['slot_count'] = value['slot_count']
                if 'type' in value: snapshot['type'] = value['type']
                self.containers.pop(key, None)
                self.containers[key] = snapshot
                while len(self.containers) > 8:
                    self.containers.pop(next(iter(self.containers)))
                    self.evicted_containers += 1
            elif not succeeded and (tool == 'transfer_container_item' or (result.get('error') or {}).get('code') in (
                    'stale_slot', 'partial_transfer', 'effect_unconfirmed', 'timeout', 'disconnected')):
                self.invalidate('unconfirmed_container_state', position)
        elif tool in ('collect_blocks', 'dig_block', 'place_block', 'interact', 'smelt') and key in self.containers:
            self.invalidate('possible_container_mutation', position)
        if not succeeded:
            error = clean(result.get('error') or {})
            details = error.get('details') or {}
            navigation = details.get('navigation') if isinstance(details, dict) else None
            # Keep bounded navigation evidence, without retaining arbitrary recipe/detail lists.
            error = {k: str(error[k])[:512] for k in ('code', 'message') if k in error}
            signature = json.dumps([tool, args, error] + ([dimension] if dimension else []), sort_keys=True)
            if isinstance(navigation, dict):
                summary = {k: navigation[k] for k in ('dimension', 'failure_kind', 'reachability', 'stage',
                           'observations', 'goal_condition', 'requested_target', 'adjacent_non_air',
                           'sampling', 'unavailable') if k in navigation}
                if len(json.dumps(summary)) <= 2048:
                    error['details'] = {'navigation': summary}
            if tool == 'collect_blocks' and isinstance(details, dict) and details.get('warnings'):
                error.setdefault('details', {}).update(collection_warning_facts(details['warnings']))
            old = next((x for x in self.failures if x['_signature'] == signature), None)
            count = (old['count'] if old else 0) + 1
            if old: self.failures.remove(old)
            self.failures.append({'tool': tool, 'arguments': args, 'error': error, 'count': count,
                                  'observed_action': self.index, '_signature': signature, **dimension})
            self.failures = self.failures[-8:]
        elif tool not in READ_ONLY:
            effect = {'tool': tool, 'arguments': args, 'observed_action': self.index, **dimension}
            if isinstance(value, dict):
                # Wave-39G: Strip redundant 30-item final_inventory/steps/errors from confirmed_operations for skill_*
                # (shrinks memory.confirmed_operations from ~8.3KB down to ~1KB -> eliminates 16K CONTEXT_TRIM!).
                omit_keys = {'slots', 'final_inventory', 'steps', 'errors'} if str(tool).startswith('skill_') else {'slots'}
                detail = clean({k: v for k, v in value.items() if k not in omit_keys})
                effect['result'] = detail if len(json.dumps(detail)) <= 2048 else {'omitted_for_budget': True}
                if tool == 'collect_blocks' and detail.get('warnings') and 'omitted_for_budget' in effect['result']:
                    effect['result'].update(collection_warning_facts(detail['warnings']))
            self.effects.append(effect)
            self.effects = self.effects[-8:]

    def views(self):
        """Prefer facts over prose/history; explicitly report any budget omissions."""
        containers = list(self.containers.values())
        variants = [(8, 8, 8), (8, 2, 2), (8, 0, 0), (4, 0, 0), (2, 0, 0), (1, 0, 0), (0, 0, 0)]
        previous = None
        for nc, ne, nf in variants:
            selected = containers[-nc:] if nc else []
            effects = self.effects[-ne:] if ne else []
            failures = self.failures[-nf:] if nf else []
            view = {}
            if selected: view['containers'] = copy.deepcopy(selected)
            if effects: view['confirmed_operations'] = copy.deepcopy(effects)
            if failures:
                view['past_failures'] = [{k: copy.deepcopy(v) for k, v in f.items() if k != '_signature'} for f in failures]
            omitted = {'containers': len(containers)-len(selected), 'operations': len(self.effects)-len(effects),
                       'failures': len(self.failures)-len(failures)}
            if any(omitted.values()): view['omitted_for_budget'] = omitted
            if self.evicted_containers: view['evicted_container_observations'] = self.evicted_containers
            if view:
                view['notice'] = 'Historical tool evidence, not task completion. Reinspect stale or omitted containers; never invent keys.'
            encoded = json.dumps(view, sort_keys=True)
            if encoded != previous:
                yield view
                previous = encoded
