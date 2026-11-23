"""Request-local native reasoning for the Thinking role, including shared RL policies."""
import json
from contextlib import contextmanager
from contextvars import ContextVar


ACTIVATE_THINK = {
    'name': 'activate_think',
    'description': 'Request one reasoning turn before your next action. Act directly when reasoning is unnecessary.',
    'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False},
}

_override = ContextVar('thinking_request_override', default=None)


def reasoning_enabled(default=None):
    value = _override.get()
    return default if value is None else value


@contextmanager
def thinking_request(enabled):
    token = _override.set(enabled)
    try:
        yield
    finally:
        _override.reset(token)


def activation_result(call_id):
    return dict(call_id=call_id, tool='activate_think', status='succeeded',
                data={'reasoning': 'enabled for the next generation only'})


def follows_activation(messages):
    """Read the preceding assistant turn and its acknowledged tool result in an SFT row."""
    for i in range(len(messages)-1, -1, -1):
        message = messages[i]
        if message['role'] != 'assistant':
            continue
        calls = message.get('tool_calls') or []
        if len(calls) != 1 or calls[0]['function']['name'] != 'activate_think':
            return False
        for reply in messages[i+1:]:
            if reply['role'] == 'tool' and reply.get('tool_call_id') == calls[0]['id']:
                result = reply['content']
                if isinstance(result, str):
                    result = json.loads(result)
                return isinstance(result, dict) and result.get('status') == 'succeeded'
        return False
    return False
