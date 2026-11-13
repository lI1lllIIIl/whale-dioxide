"""Role-specific prompt and native function contract for the trainable planner."""
import copy
import hashlib
import json
from .config import ROOT
from harness.context import clean
from .interface import MAX_GENERATION_SECONDS, model_tools


PROMPT = (ROOT/'configs/rl/thinking-system-prompt.txt').read_text().strip()
SWITCH_TO_TASK = {
    'name': 'switch_mode',
    'description': ('Leave thinking mode by assigning one bounded, observable subgoal to the frozen Task model. '
                    'The payload must be a self-contained task contract.'),
    'parameters': {'type': 'object', 'additionalProperties': False, 'required': ['mode', 'payload'], 'properties': {
        'mode': {'type': 'string', 'enum': ['task']},
        'payload': {'type': 'string', 'minLength': 1, 'maxLength': 8192},
    }},
}


def interface_manifest(policy_config):
    contract = {'version': 1, 'role': 'thinking', 'policy': copy.deepcopy(policy_config),
                'system_prompt': PROMPT, 'tools': model_tools([SWITCH_TO_TASK]),
                'enable_thinking': True, 'repetition_penalty': 1.0,
                'max_generation_seconds': MAX_GENERATION_SECONDS,
                'observation_encoding': 'thinking-atomic-v1'}
    payload = json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()
    return {**contract, 'sha256': hashlib.sha256(payload).hexdigest()}


def sample_decision(policy, overall_goal, state, seed, reference=False, max_time=MAX_GENERATION_SECONDS):
    if not policy.enable_thinking:
        raise ValueError('Thinking rollout requires enable_thinking=True')
    contract = interface_manifest(policy.config)
    expected = policy.metadata.get('checkpoint_interface_sha256')
    if expected and expected != contract['sha256']:
        raise ValueError('Thinking checkpoint prompt or tool interface differs')
    tools = contract['tools']
    messages = [
        {'role': 'system', 'content': PROMPT},
        {'role': 'user', 'content': json.dumps({'kind': 'mode_entry', 'from': None, 'to': 'thinking',
                                               'payload': overall_goal}, ensure_ascii=False, separators=(',', ':'))},
        {'role': 'user', 'content': json.dumps({'kind': 'observation', 'state': clean(state)},
                                               ensure_ascii=False, separators=(',', ':'))},
    ]
    prompt_ids = policy.encode(messages, tools)
    sample = policy.sample(prompt_ids, tools, seed, reference,
                           max_time=min(MAX_GENERATION_SECONDS, max_time))
    return {'messages': messages, 'sample': sample, 'interface': contract}
