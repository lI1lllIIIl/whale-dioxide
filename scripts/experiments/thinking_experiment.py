"""Run phased Thinking training followed by frozen evaluation of its final checkpoint."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

from training.config import ROOT
from training.parallel_survival import write


def evaluation_config(training, manifest):
    if manifest.get('status') != 'completed' or not manifest.get('checkpoint'):
        raise ValueError('Evaluation requires successfully saved training checkpoint')
    config = copy.deepcopy(training)
    config.update(split='eval', initial_checkpoint=manifest['checkpoint'],
        world_seed_start=training['world_seed_start']+training['rounds']*training['max_worlds'])
    return config


def run(config_path, out, *, launch=subprocess.run):
    config = json.loads(Path(config_path).read_text())
    out = Path(out).resolve()
    if not out.is_relative_to(ROOT/'runs') or out == ROOT/'runs': raise ValueError('Use a fresh runs directory')
    out.mkdir(exist_ok=False)
    write(out/'config.json', config)
    result = dict(training_status='pending', evaluation_status='pending', status='running')
    write(out/'finished.json', result)
    try:
        for phase, module, command, extra in (
                ('training', 'training.vllm_thinking', 'train', []),
                ('evaluation', 'training.survival_eval', 'evaluate', ['--thinking-experiment'])):
            path = out/('config.json' if phase == 'training' else 'evaluation-config.json')
            if phase == 'evaluation':
                trained = json.loads((out/'training/manifest.json').read_text())
                write(path, evaluation_config(config, trained))
            result[phase+'_status'] = 'running'; write(out/'finished.json', result)
            process = launch([sys.executable, '-u', '-B', '-m', module, command,
                '--config', str(path), '--output', str(out/phase), *extra], cwd=ROOT, check=False)
            result[phase+'_exit_code'] = process.returncode
            manifest_path = out/phase/'manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            result[phase+'_status'] = manifest.get('status') or 'failed'
            if process.returncode or result[phase+'_status'] != 'completed':
                result[phase+'_status'] = 'failed'
                raise RuntimeError(phase+' failed')
        result['status'] = 'completed'
    except BaseException as error:
        if result.get(phase+'_status') in ('pending','running'): result[phase+'_status']='failed'
        if result['training_status'] != 'completed' and result['evaluation_status']=='pending':
            result['evaluation_status']='not_run'
        result.update(status='failed', error=repr(error))
        raise
    finally:
        write(out/'finished.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); run(args.config, args.output)


if __name__ == '__main__': main()
