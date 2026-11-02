"""Explicit real-game witness check. No model loading or optimizer updates."""
import argparse
import json
from pathlib import Path
import traceback
from .generator import FAMILIES, generate, task, ROOT
from .runtime import witness
from scripts.workspace import source_files, archive_sources
from training.environment import MinecraftEnv


def run_case(family, split, seed, directory):
    directory.mkdir(exist_ok=False)
    record = dict(family=family, split=split, seed=seed, status='running', steps=[], uses_model=False)
    env = None
    def save(): (directory/'result.json').write_text(json.dumps(record, indent=2)+'\n')
    try:
        spec = generate(family, split, seed)
        env = MinecraftEnv(ROOT/'configs/rl/environment-stage1.json', ROOT/'configs/rl/tasks-stage1.json', directory)
        initial = env.reset('stage1-'+family, split, scenario_seed=seed)
        record['initial'] = initial
        def step(tool, arguments):
            transition = env.step(tool, arguments)
            record['steps'].append(dict(tool=tool, arguments=arguments, transition=transition)); save()
            return transition
        final = witness(spec, initial, step)
        record.update(status='succeeded', success=final['success'], thinking_accepted=final['thinking_accepted'])
    except BaseException:
        record.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        if env: env.close()
        save()
        if (directory/'cleanup-errors.json').exists(): raise RuntimeError('Test server cleanup failed')
    return {key:record[key] for key in ['family','split','seed','status','success','thinking_accepted']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=FAMILIES, action='append')
    parser.add_argument('--split', choices=['train', 'eval'], default='eval')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--coverage', action='store_true', help='Find one solvable and one blocked seed for each selected family')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory==ROOT/'runs': raise ValueError('Use a fresh runs directory')
    directory.mkdir(exist_ok=False)
    archive_sources(directory/'workspace-source.zip', source_files())
    for family in args.family or FAMILIES:
        seeds = [args.seed]
        if args.coverage:
            seeds = [next(seed for seed in range(args.seed,args.seed+256) if generate(family,args.split,seed)['outcome']==outcome)
                     for outcome in ['solvable','blocked']]
        for seed in seeds:
            print(json.dumps(run_case(family, args.split, seed, directory/(family+'-'+str(seed)))), flush=True)


if __name__ == '__main__': main()
