"""Complete checkpoints at optimizer/rollout boundaries, never mid-group resume."""
import hashlib
import json
from pathlib import Path
import random
from .config import local_path
from .objective import PPO_CREDIT_VERSION
from harness.model_coordinates import world_model_interface, world_model_interface_sha256


SFT_CREDIT_VERSION = 'supervised-completion-v1'  # Legacy full-completion checkpoints.
COORDINATE_SFT_CREDIT_VERSION = 'supervised-coordinate-tokens-v1'
SFT_CREDIT_VERSIONS = frozenset((SFT_CREDIT_VERSION, COORDINATE_SFT_CREDIT_VERSION))
ACTOR_INITIALIZATION_VERSION = 'task-world-sft-actor-to-ppo-v2'


def require_world_checkpoint(record):
    """Reject old/missing model contracts for peers and frozen HF/vLLM alike."""
    from harness.coordinates import coordinate_contract
    if (record.get('coordinates') != coordinate_contract() or
            record.get('model_interface_sha256') != world_model_interface_sha256()):
        raise ValueError('Checkpoint world-coordinate model interface differs or was not recorded')

    if record.get('experiment') == 'local-map-sft':
        from .interface import model_tools
        contract = world_model_interface()
        source = record.get('interface')
        expected_tools = model_tools([*contract['tools'], contract['switch_tools']['task']])
        if (not isinstance(source, dict) or source.get('coordinates') != contract['coordinates'] or
                source.get('prompt') != contract['prompts']['task'] or source.get('tools') != expected_tools or
                source.get('enable_thinking') is not False or record.get('interface_sha256') !=
                hashlib.sha256(json.dumps(source, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()):
            raise ValueError('SFT source prompt/tool/coordinate interface differs or was not recorded')


def sft_actor_checkpoint(directory, policy_config):
    """Validate only the actor artifacts of the repository's Task SFT format.

    SFT optimizer/RNG are provenance, never PPO training state. The source
    must match the current world-coordinate model interface before actor import.
    """
    directory = local_path(str(directory))
    record = json.loads((directory/'checkpoint.json').read_text())
    saved = record.get('config', {})
    if (record.get('schema_version') != 2 or record.get('experiment') != 'local-map-sft' or
            record.get('credit_assignment') not in SFT_CREDIT_VERSIONS or
            saved.get('role') != 'survival-task' or saved.get('algorithm') != {'name': 'sft'}):
        raise ValueError('Actor initialization requires a Task local-map SFT checkpoint')
    require_world_checkpoint(record)
    source_policy = saved.get('policy', {})
    for key in ('model', 'family', 'revision', 'model_dir', 'quantization', 'lora_r', 'lora_alpha'):
        if key not in source_policy or source_policy[key] != policy_config[key]:
            raise ValueError('SFT actor policy identity differs: '+key)
    for key in ('model', 'revision', 'quantization', 'lora_r', 'lora_alpha'):
        if record.get('base', {}).get(key) != source_policy[key]:
            raise ValueError('SFT actor base identity differs: '+key)
    if type(record.get('policy_version')) is not int or record['policy_version'] < 0:
        raise ValueError('Invalid SFT source policy version')
    artifacts = record.get('artifacts_sha256', {})
    required = {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json'}
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError('Incomplete SFT actor artifact manifest')
    for name, expected in artifacts.items():
        if not name.startswith('adapter/'): continue
        path = (directory/name).resolve()
        if (not path.is_relative_to(directory/'adapter') or not path.is_file() or digest(path) != expected):
            raise ValueError('SFT actor artifact mismatch: '+name)
    return record


def sft_actor_provenance(directory, record, policy_config):
    directory = local_path(str(directory))
    return dict(mode=ACTOR_INITIALIZATION_VERSION, checkpoint=str(directory.relative_to(local_path('.'))),
        checkpoint_manifest_sha256=digest(directory/'checkpoint.json'),
        actor_sha256=record['artifacts_sha256']['adapter/adapter_model.safetensors'],
        source_policy_version=record['policy_version'], policy_version=0,
        source_credit_assignment=record['credit_assignment'],
        source_supervision=record.get('supervision'),
        source_interface_sha256=record.get('interface_sha256'), source_policy=record['config']['policy'],
        target_policy=policy_config, critic='fresh_zero_initialized', optimizer='fresh', rng='stage_seed')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rng_state():
    import torch
    state = {'python': random.getstate(), 'torch': torch.get_rng_state(),
             'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    try:
        import numpy as np
        name, keys, pos, has_gauss, cached = np.random.get_state()
        state['numpy'] = (name, keys.tolist(), pos, has_gauss, cached)
    except ImportError:
        pass
    return state


def restore_rng(state):
    import torch
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA device topology differs')
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'numpy' in state:
        import numpy as np
        name, keys, pos, has_gauss, cached = state['numpy']
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))


def save_checkpoint(directory, policy, optimizer, config, interface_sha256, next_group, *, continuation=None):
    import torch
    directory = Path(directory)
    if continuation is not None:
        role = config['role'].removeprefix('survival-')
        if (continuation.get('interface_sha256') != interface_sha256 or
                continuation.get('policy_versions', {}).get(role) != policy.version):
            raise ValueError('Continuation differs from saved policy/interface')
    policy.save(directory/'adapter')
    torch.save(optimizer.state_dict(), directory/'optimizer.pt')
    torch.save(rng_state(), directory/'rng.pt')
    if continuation is not None:
        (directory/'continuation.json').write_text(json.dumps(continuation, ensure_ascii=False, allow_nan=False)+'\n')
    artifacts = [p for p in directory.rglob('*') if p.is_file() and
                 (p.is_relative_to(directory/'adapter') or p.name in ['optimizer.pt', 'rng.pt', 'continuation.json'])]
    record = {'schema_version': 2,
              'credit_assignment': PPO_CREDIT_VERSION if config['algorithm']['name'] == 'ppo' else 'episode-grpo-v1',
              'base': policy.metadata, 'policy_version': policy.version,
              **({'initialization': policy.metadata['training_initialization']}
                 if 'training_initialization' in policy.metadata else {}),
              'config': config, 'interface_sha256': interface_sha256, 'next_group': next_group,
              **(dict(coordinates=world_model_interface()['coordinates'],
                      model_interface_sha256=world_model_interface_sha256())
                 if config.get('role') in ('survival-thinking', 'survival-task') else {}),
              **({'reward_source_sha256': digest(local_path(config['reward_source']))}
                 if config.get('role') in ('survival-thinking', 'survival-task', 'interrupt') else
                 {'tasks_sha256': digest(local_path(config['tasks']))}),
              'artifacts_sha256': {p.relative_to(directory).as_posix(): digest(p) for p in artifacts}}
    temporary = directory/'checkpoint.tmp'
    temporary.write_text(json.dumps(record, indent=2)+'\n')
    temporary.replace(directory/'checkpoint.json')  # Presence means all preceding artifacts were saved.
    return record


def load_continuation(directory):
    """Read only a continuation covered by the boundary checkpoint's checksum."""
    directory = Path(directory)
    record = json.loads((directory/'checkpoint.json').read_text())
    path = directory/'continuation.json'
    expected = record.get('artifacts_sha256', {}).get('continuation.json')
    if not expected or not path.is_file() or digest(path) != expected:
        raise ValueError('Missing or corrupt continuation artifact')
    value = json.loads(path.read_text())
    role = record['config']['role'].removeprefix('survival-')
    if (value.get('interface_sha256') != record['interface_sha256'] or
            value.get('policy_versions', {}).get(role) != record['policy_version']):
        raise ValueError('Continuation differs from saved policy/interface')
    return value


def restore_checkpoint(directory, policy, optimizer, config, interface_sha256):
    import torch
    directory = local_path(str(directory))
    record = json.loads((directory/'checkpoint.json').read_text())
    if record.get('schema_version') != 2: raise ValueError('Resume requires a complete schema-v2 boundary checkpoint')
    if config['algorithm']['name'] == 'ppo' and record.get('credit_assignment') != PPO_CREDIT_VERSION:
        raise ValueError('PPO checkpoint credit assignment differs; legacy token-value resume is unsupported')
    expected = {k: v for k, v in config.items() if k not in ['max_groups', 'max_run_seconds']}
    saved = {k: v for k, v in record['config'].items() if k not in ['max_groups', 'max_run_seconds']}
    if expected != saved: raise ValueError('Resume configuration differs beyond run/group budgets')
    if record['interface_sha256'] != interface_sha256: raise ValueError('Resume policy interface differs')
    if config.get('role') in ('survival-thinking','survival-task','interrupt'):
        if record.get('reward_source_sha256') != digest(local_path(config['reward_source'])):
            raise ValueError('Reward source changed since checkpoint')
    elif record.get('tasks_sha256') != digest(local_path(config['tasks'])):
        raise ValueError('Task catalogue changed since checkpoint')
    artifacts = record.get('artifacts_sha256')
    if not isinstance(artifacts, dict) or not {'optimizer.pt', 'rng.pt'}.issubset(artifacts) or not any(name.startswith('adapter/') for name in artifacts):
        raise ValueError('Incomplete checkpoint artifact manifest')
    start = record['next_group']
    if type(start) is not int or not 0 < start < config['max_groups']: raise ValueError('No remaining groups in requested resume budget')
    for name, expected_hash in artifacts.items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory) or digest(path) != expected_hash: raise ValueError('Checkpoint artifact mismatch: ' + name)
    policy.load_training_adapter(directory/'adapter')
    optimizer.load_state_dict(torch.load(directory/'optimizer.pt', map_location='cpu', weights_only=True))
    restore_rng(torch.load(directory/'rng.pt', map_location='cpu', weights_only=True))
    if policy.version != record['policy_version']: raise ValueError('Policy version differs from boundary checkpoint')
    return start
