"""Explicit entrypoints: validate is offline; collect/train own the real test server."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import traceback
from .config import ROOT, local_path, read_config


def validate(config):
    subprocess.run(['node', str(ROOT / 'src/rl/check.ts'), str(local_path(config['environment'])),
                    str(local_path(config['tasks']))], cwd=ROOT, check=True)
    from .interface import interface_manifest
    stage1 = [identifier.startswith('stage1-') for identifier in config['task_ids']]
    if any(stage1) and not all(stage1): raise ValueError('Do not mix stage-one and legacy policy interfaces')
    tools = json.loads(subprocess.check_output(['node', str(ROOT / 'scripts/tool_contract.ts'), 'spec-stage1' if all(stage1) else 'spec'], cwd=ROOT, text=True))
    task_policy = config.get('task_policy', config['policy'])
    task_contract = interface_manifest(task_policy, tools)
    if config.get('role') != 'thinking':
        return task_contract
    from .thinking_interface import interface_manifest as thinking_interface_manifest
    checkpoint = json.loads((local_path(config['task_adapter']).parent/'checkpoint.json').read_text())
    if checkpoint['config']['policy'] != config['task_policy']:
        raise ValueError('Frozen Task checkpoint policy differs from configured Task policy')
    if checkpoint['base'].get('thinking') is not False:
        raise ValueError('Frozen Task checkpoint was not trained with thinking disabled')
    if checkpoint.get('interface_sha256') != task_contract['sha256']:
        raise ValueError('Frozen Task checkpoint prompt or tool interface differs')
    return {'version': 1, 'role': 'thinking-training',
            'thinking': thinking_interface_manifest(config['policy']),
            'frozen_task': task_contract,
            'frozen_task_checkpoint': {
                'adapter': config['task_adapter'],
                'policy_version': checkpoint['policy_version'],
                'sha256': checkpoint['artifacts_sha256']['adapter/adapter_model.safetensors']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'collect', 'train'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--adapter', type=Path, help='Saved group adapter directory; collect/evaluation only')
    parser.add_argument('--resume', type=Path, help='Complete group directory checkpoint; train only, new output required')
    args = parser.parse_args()
    if args.adapter is not None and args.command != 'collect': raise ValueError('--adapter requires collect')
    if args.resume is not None and args.command != 'train': raise ValueError('--resume requires train')
    config = read_config(args.config)
    contract = validate(config)
    if args.command == 'validate':
        print('OK training configuration; no model load, game connection or weight update'); return
    if args.command == 'train' and config['split'] != 'train':
        raise ValueError('Refusing to train on evaluation fixtures')
    if config.get('role') == 'thinking' and args.command != 'train':
        raise ValueError('Thinking-role configuration is train-only')
    if args.output is None:
        raise ValueError('--output is required and must name a new directory under runs/')
    directory = args.output.resolve()
    if not directory.is_relative_to(ROOT / 'runs') or directory == ROOT / 'runs':
        raise ValueError('Use a new output directory under the workspace runs/')
    directory.mkdir(parents=True, exist_ok=False)
    from scripts.workspace import archive_sources, source_files
    import hashlib
    hashes = archive_sources(directory / 'workspace-source.zip', source_files())
    manifest = {'schema_version': 1, 'kind': 'grouped-policy-training', 'status': 'preparing',
                'started_at_utc': datetime.now(timezone.utc).isoformat(), 'mode': args.command, 'config': config,
                'source_sha256': hashes, 'source_archive_sha256': hashlib.sha256((directory / 'workspace-source.zip').read_bytes()).hexdigest(),
                'optimizer_steps': 0, 'interface': contract}
    def save():
        temporary = directory / 'manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.replace(directory / 'manifest.json')
    save()
    environment = None
    policy = None
    frozen_task = None
    try:
        from .policy import HFPolicy
        from .environment import MinecraftEnv
        from .interface import policy_interface
        # The game is not started until reset, after all model loading succeeds.
        if config.get('role') == 'thinking':
            policy = HFPolicy(config['policy'], config['seed'], trainable=True, enable_thinking=True,
                              with_value_head=config['algorithm']['name'] == 'ppo')
            frozen_task = HFPolicy(config['task_policy'], config['seed'], trainable=False,
                                   adapter_dir=local_path(config['task_adapter']), enable_thinking=False)
            policy_interface(frozen_task, contract['frozen_task']['tools'])
            manifest['policy'] = policy.metadata
            manifest['frozen_task_policy'] = frozen_task.metadata
            manifest['gradient_boundary'] = ('thinking_lora_and_value_head' if policy.value_head is not None
                                             else 'thinking_lora_only')
        else:
            policy = HFPolicy(config['policy'], config['seed'], trainable=args.command == 'train', adapter_dir=args.adapter,
                              with_value_head=args.command == 'train' and config['algorithm']['name'] == 'ppo')
            policy_interface(policy, contract['tools'])
            manifest['policy'] = policy.metadata
        environment = MinecraftEnv(local_path(config['environment']), local_path(config['tasks']), directory)
        if config.get('role') == 'thinking':
            actual = policy_interface(frozen_task, environment.spec['tools'])
            if actual['sha256'] != contract['frozen_task']['sha256']:
                raise ValueError('Worker tool registry changed since validation')
        else:
            actual = policy_interface(policy, environment.spec['tools'])
            if actual['sha256'] != contract['sha256']:
                raise ValueError('Worker tool registry changed since validation')
        manifest['status'] = 'running'; save()
        if args.resume is not None: manifest['resumed_from'] = str(local_path(str(args.resume)).relative_to(ROOT))
        if config.get('role') == 'thinking':
            from .thinking import run
            result = run(config, policy, frozen_task, environment, directory, resume=args.resume)
        else:
            from .trainer import run
            result = run(config, policy, environment, directory, train=args.command == 'train',
                         resume=args.resume, adapter_dir=args.adapter)
        manifest.update({'status': 'completed', **result})
    except BaseException as error:
        manifest['status'] = 'interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'failed'
        manifest['error'] = repr(error)
        (directory / 'error.txt').write_text(traceback.format_exc())
        # Completed earlier groups remain visible even if a later group fails.
        results = [json.loads(path.read_text()) for path in directory.glob('group-*/result.json')]
        manifest['optimizer_steps'] = sum(group['optimizer_steps'] for group in results)
        for path in directory.glob('group-*/invalid-group.json'):
            if not (path.parent/'result.json').exists():
                manifest['optimizer_steps'] += json.loads(path.read_text()).get('applied_optimizer_steps', 0)
        raise
    finally:
        try:
            if environment: environment.close()
        finally:
            manifest['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            manifest['cleanup_errors'] = (directory / 'cleanup-errors.json').exists()
            if policy is not None: manifest['policy_version_final'] = policy.version
            if frozen_task is not None: manifest['frozen_task_policy_version_final'] = frozen_task.version
            save()


if __name__ == '__main__':
    main()
