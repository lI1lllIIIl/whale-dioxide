#!/usr/bin/env python3
"""Explicit real-game iron-pickaxe acceptance chain; no model or weight updates."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.environment import MinecraftEnv
from scripts.workspace import archive_sources, source_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'eval'], default='train')
    args = parser.parse_args()
    directory = args.output.resolve()
    if not directory.is_relative_to(ROOT / 'runs') or directory == ROOT / 'runs': raise ValueError('Use a new runs/ directory')
    directory.mkdir(parents=True, exist_ok=False)
    source = archive_sources(directory / 'workspace-source.zip', source_files())
    record = {'kind': 'scripted-real-skill-chain', 'started_at': datetime.now(timezone.utc).isoformat(),
              'source_sha256': source, 'split': args.split, 'steps': [], 'status': 'running'}
    def save(): (directory / 'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    env = None
    try:
        env = MinecraftEnv(ROOT / 'configs/rl/environment.json', ROOT / 'configs/rl/tasks.json', directory)
        record['initial'] = env.reset('iron-pickaxe', args.split); save()
        def step(tool, **arguments):
            result = env.step(tool, arguments)
            record['steps'].append({'tool': tool, 'arguments': arguments, 'transition': result}); save()
            print(json.dumps({'step': len(record['steps']), 'tool': tool, 'status': (result['tool_result'] or {}).get('status'),
                              'inventory': (result['observation'] or {}).get('inventory'), 'reason': result['reason']}), flush=True)
            if not result['tool_result'] or result['tool_result']['status'] != 'succeeded': raise RuntimeError('Skill failed: ' + json.dumps(result['tool_result']))
            if (result['terminated'] or result['truncated']) and not result['success']: raise RuntimeError('Skill chain terminated prematurely')
            return result['tool_result']['data']['result']
        wood = 'oak' if args.split == 'train' else 'birch'
        step('collect_blocks', block=wood+'_log', count=6, radius=16)
        step('craft', item=wood+'_planks', count=24, table_position=None)
        step('craft', item='crafting_table', count=1, table_position=None)
        step('craft', item='stick', count=8, table_position=None)
        table = step('place_nearby', item='crafting_table')['position']
        step('craft', item='wooden_pickaxe', count=1, table_position=table)
        stone = next(block['position'] for block in record['initial']['observation']['known_blocks'] if block['name'] == 'stone')
        step('navigate', position=stone, range=2)
        step('collect_blocks', block='stone', count=11, radius=16)
        step('navigate', position=table, range=2)
        step('craft', item='stone_pickaxe', count=1, table_position=table)
        step('collect_blocks', block='coal_ore', count=1, radius=16)
        step('collect_blocks', block='iron_ore', count=3, radius=16)
        step('navigate', position=table, range=2)
        step('craft', item='furnace', count=1, table_position=table)
        furnace = step('place_nearby', item='furnace')['position']
        step('smelt', item='raw_iron', fuel='coal', count=3, furnace_position=furnace)
        step('craft', item='iron_pickaxe', count=1, table_position=table)
        final = record['steps'][-1]['transition']
        if not final['success']: raise RuntimeError('Independent evaluator did not confirm iron pickaxe')
        record['status'] = 'succeeded'; record['final'] = final
    except BaseException:
        record['status'] = 'failed'; record['error'] = traceback.format_exc(); raise
    finally:
        if env: env.close()
        record['finished_at'] = datetime.now(timezone.utc).isoformat(); save()


if __name__ == '__main__': main()
