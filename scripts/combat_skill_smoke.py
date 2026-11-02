#!/usr/bin/env python3
"""Explicit real-server melee acceptance; an admin-provided sword/normal husk, NOT a model benchmark."""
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
    args = parser.parse_args()
    directory = args.output.resolve()
    if not directory.is_relative_to(ROOT/'runs') or directory == ROOT/'runs': raise ValueError('Use a new runs/ directory')
    directory.mkdir(parents=True, exist_ok=False)
    record = {'kind': 'controlled-combat-skill-acceptance', 'status': 'running',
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
        admin('give AIMCRL minecraft:iron_sword 1')
        for _ in range(10):
            state = step('observe')['observation']
            if state['inventory'].get('iron_sword',0)==1: break
            time.sleep(.2)
        else: raise RuntimeError('Acceptance sword did not arrive')
        step('equip',item='iron_sword',slot='hand')
        origin = record['initial']['observation']['position']
        admin(f'summon minecraft:husk {origin["x"]+5} {origin["y"]} {origin["z"]+2} {{Tags:["aimc_combat_smoke"],PersistenceRequired:1b}}')
        for _ in range(10):
            state = step('observe')['observation']
            enemies = [entity for entity in state['nearby_entities'] if entity['name']=='husk' and entity.get('attackable')]
            if enemies: break
            time.sleep(.2)
        else: raise RuntimeError('Acceptance husk did not appear')
        result = step('attack_entity',entity_id=enemies[0]['id'],leash_radius=16,min_health=6)
        evidence = result['tool_result']['data']['result']
        if not evidence['death_confirmed'] or evidence['attacks_sent']<1 or evidence['hurt_events_observed']<1: raise RuntimeError('Missing server combat evidence')
        if not result['observation']['connected'] or result['observation']['health']<=6: raise RuntimeError('Bot did not survive above health floor')
        record.update(status='succeeded',combat_evidence=evidence)
    except BaseException:
        record.update(status='failed',error=traceback.format_exc()); raise
    finally:
        if env: env.close()
        record['finished_at']=datetime.now(timezone.utc).isoformat(); save()


if __name__=='__main__': main()
