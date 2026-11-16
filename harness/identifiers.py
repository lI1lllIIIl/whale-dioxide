"""Short model references with lossless, scope-local internal identities."""
import copy
import json


IDENTIFIER_VERSION = 'scoped-model-identifiers-v1'
FIELDS = {
    'episode_id': 'w', 'world_episode_id': 'w',
    'task_id': 't', 'logical_task_id': 't', 'issued_task_id': 't',
    'final_task_id': 't', 'task_ids': 't',
    'assignment_id': 'a',
    'decision_id': 'd', 'assigned_by_decision_id': 'd', 'origin_thinking_decision_id': 'd',
    'retained_decision_ids': 'd', 'excluded_decision_ids': 'd',
    'evidence_id': 'e', 'evidence_ids': 'e', 'environment_evidence': 'e',
    'contribution_id': 'c', 'fact_id': 'f',
    'call_id': 'call', 'tool_call_id': 'call',
}
JSON_FIELDS = {'payload', 'contract', 'arguments', 'request', 'report', 'return_payload'}


class ModelIdentifiers:
    """One mapping per live world/session, or per complete reward request.

    Keys are namespaced by purpose. Equal raw contribution IDs stay equal, and
    distinct IDs stay distinct even when their displayed observations coincide.
    """
    def __init__(self, mappings=None):
        self.mappings = copy.deepcopy(mappings or {})
        self.inverse = {prefix: {alias: raw for raw, alias in mapping.items()}
                        for prefix, mapping in self.mappings.items()}

    def snapshot(self):
        return copy.deepcopy(self.mappings)

    def _identifier(self, value, prefix, decode, strict):
        mapping = self.mappings.setdefault(prefix, {})
        inverse = self.inverse.setdefault(prefix, {})
        if decode:
            if strict and value not in inverse:
                raise ValueError('Unknown model identifier: ' + value)
            return inverse.get(value, value)
        if value not in mapping:
            alias = prefix + str(len(mapping)+1)
            mapping[value] = alias
            inverse[alias] = value
        return mapping[value]

    def data(self, value, *, decode=False, strict=False, field=None):
        if isinstance(value, list):
            return [self.data(item, decode=decode, strict=strict, field=field) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key == 'facts' and isinstance(item, dict):
                    result[key] = {self._identifier(name, 'f', decode, strict):
                        self.data(fact, decode=decode, strict=strict) for name, fact in item.items()}
                else:
                    result[key] = self.data(item, decode=decode, strict=strict, field=key)
            return result
        if isinstance(value, str):
            if field in JSON_FIELDS:
                try: parsed = json.loads(value)
                except (ValueError, TypeError): pass
                else:
                    if isinstance(parsed, (dict, list)):
                        mapped = self.data(parsed, decode=decode, strict=strict)
                        if mapped != parsed:
                            return json.dumps(mapped, ensure_ascii=False, separators=(',', ':'))
            if field in FIELDS:
                return self._identifier(value, FIELDS[field], decode, strict)
        return copy.deepcopy(value)

    def messages(self, messages):
        result = copy.deepcopy(messages)
        for message in result:
            if message.get('role') in ('user', 'tool'):
                try: parsed = json.loads(message.get('content') or '')
                except (ValueError, TypeError): pass
                else:
                    mapped = self.data(parsed)
                    if mapped != parsed:
                        message['content'] = json.dumps(mapped, ensure_ascii=False, separators=(',', ':'))
            if 'tool_call_id' in message:
                message['tool_call_id'] = self.data(message['tool_call_id'], field='tool_call_id')
            for call in message.get('tool_calls') or []:
                if isinstance(call.get('id'), str):
                    call['id'] = self._identifier(call['id'], 'call', False, False)
                function = call.get('function', {})
                if 'arguments' in function:
                    function['arguments'] = self.data(function['arguments'], field='arguments')
        return result

    def resolve_message(self, message):
        result = copy.deepcopy(message)
        for call in result.get('tool_calls') or []:
            function = call.get('function', {})
            if 'arguments' in function:
                function['arguments'] = self.data(function['arguments'], decode=True, field='arguments')
        # A newly generated tool call owns its native ID; it is not a reference
        # to an old call. Its matching result will be aliased on the next input.
        return result
