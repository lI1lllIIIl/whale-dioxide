#!/usr/bin/env python3
"""Explicit ranged acceptance; supplied weapon/arrows, normal-health husk. Static and moving cases, NOT a model benchmark."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.environment import MinecraftEnv
from scripts.workspace import archive_sources, source_files
from baseline_fixture import console


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weapon', choices=['bow','crossbow'], required=True)
    parser.add_argument('--moving', action='store_true', help='At most three single-shot volleys at a moving husk; otherwise defeat a NoAI husk')
    args = parser.parse_args()
    directory = args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory == ROOT/'runs': raise ValueError('Use a new runs/ directory')
    directory.mkdir(parents=True, exist_ok=False)
    record = {'kind': 'controlled-ranged-skill-acceptance', 'weapon': args.weapon, 'moving_target': args.moving, 'status': 'running',
              'started_at': datetime.now(timezone.utc).isoformat(),
              'source_sha256': archive_sources(directory/'workspace-source.zip', source_files()),
              'administrator_setup': [], 'steps': [], 'uses_model': False}
    def save(): (directory/'result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    env = None
    try:
        env = MinecraftEnv(ROOT/'configs/rl/environment.json',ROOT/'configs/rl/tasks.json',directory)
        record['initial'] = env.reset('iron-pickaxe','eval'); save()
        def step(tool, **arguments):
            transition = env.step(tool, arguments)
            record['steps'].append({'tool': tool,'arguments': arguments,'transition': transition}); save()
            print(json.dumps({'tool': tool,'status': transition['tool_result']['status'] if transition['tool_result'] else None,
                              'error': (transition['tool_result'] or {}).get('error'),
                              'health': (transition['observation'] or {}).get('health')},ensure_ascii=False),flush=True)
            if not transition['tool_result'] or transition['tool_result']['status']!='succeeded': raise RuntimeError('Acceptance skill failed')
            return transition
        def admin(command): record['administrator_setup'].append(command); save(); console(command)
        admin(f'give AIMCRL minecraft:{args.weapon} 1')
        admin('give AIMCRL minecraft:arrow 64')
        for _ in range(10):
            state = step('observe')['observation']
            if state['inventory'].get(args.weapon,0)==1 and state['inventory'].get('arrow',0)==64: break
            time.sleep(.2)
        else: raise RuntimeError('Acceptance sword did not arrive')
        step('equip',item=args.weapon,slot='hand')
        origin = record['initial']['observation']['position']
        no_ai = '' if args.moving else ',NoAI:1b'
        admin(f'summon minecraft:husk {origin["x"]+12} {origin["y"]} {origin["z"]+2} {{Tags:["aimc_combat_smoke"],PersistenceRequired:1b{no_ai}}}')
        for _ in range(10):
            state = step('observe')['observation']
            enemies = [entity for entity in state['nearby_entities'] if entity['name']=='husk' and entity.get('attackable')]
            if enemies: break
            time.sleep(.2)
        else: raise RuntimeError('Acceptance husk did not appear')
        for attempt in range(3 if args.moving else 1):
            result = step('ranged_attack',entity_id=enemies[0]['id'],weapon=args.weapon,max_shots=1 if args.moving else 8,max_distance=16,min_health=6)
            evidence = result['tool_result']['data']['result']
            if evidence['hurt_events_observed'] > 0 or evidence['death_confirmed']: break
        if (not args.moving and not evidence['death_confirmed']) or evidence['shots_sent']<1 or evidence['hurt_events_observed']<1: raise RuntimeError('Missing server combat evidence')
        if not result['observation']['connected'] or result['observation']['health']<=6: raise RuntimeError('Bot did not survive above health floor')
        record.update(status='succeeded',ranged_evidence=evidence)
    except BaseException:
        record.update(status='failed',error=traceback.format_exc()); raise
    finally:
        if env: env.close()
        record['finished_at']=datetime.now(timezone.utc).isoformat(); save()


if __name__=='__main__': main()
