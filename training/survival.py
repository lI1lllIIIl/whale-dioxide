"""PPO fragments in a continuing natural world, with an independently bounded Task."""
import argparse
import asyncio
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from harness.cli import feedback
from harness.game import GameClient, NEARBY_BLOCKS_RADIUS, NEARBY_BLOCKS_VERSION
from harness.game_tools import TOOLS
from harness.entity_observation import ENTITY_OBSERVATION_VERSION
from harness.local_map import LOCAL_MAP_VERSION, settings as map_settings
from harness.coordinates import coordinate_contract
from harness.model_coordinates import coordinate_prompt
from harness.runner import HarnessError, HarnessOptions, Mode, ModeOptions, TransportError, switch_tool
from training.algorithms import trainable_parameters, update_group
from training.checkpoint import (digest, save_checkpoint, sft_actor_checkpoint,
    ACTOR_INITIALIZATION_VERSION, world_model_interface_sha256)
from training.config import ROOT, local_path, read_policy, read_algorithm
from training.policy import HFPolicy
from training.fragments import FragmentCollector, TASK_RETURN_VERSION, WorldBoundary
from training.objective import PPO_CREDIT_VERSION
from training.task_rewards import settings as task_reward_settings, REWARD_VERSION
from harness.task_conditions import CONDITION_VERSION
from harness.game_progress import GameProgress, is_game_advancement, reward_settings as progress_reward_settings
from harness.assistance import assisted
from harness.runtime_hints import settings as hint_settings, contract as hint_contract
from harness.interrupts import configured_manager, settings as interrupt_settings
from training.thinking_segments import (THINKING_SEGMENT_VERSION, NoTrainablePrefix, configured_scorer,
    ADVANCEMENT_MODE, require_scorer, score_behavior_samples, retained_episode, score_retained_episode)
from training.reward_scorer import settings as scorer_settings, SCORER_PROTOCOL, PROMPT_SHA256
from training.reward_evidence import EVIDENCE_VERSION
from training.world_workers import workers, concurrency, worker_locks, lock_for
from training.parallel_survival import finish
from scripts.minecraft_assets import VERSION as MINECRAFT_VERSION
from training.world_checkpoints import (BRANCH_SECONDS, RolloutStart, branch_collector,
    collector_state, install_startup_freeze)


def load_config(path):
    c = validate_config(json.loads(Path(path).read_text()))
    if c.get('initial_checkpoint'):
        stage_checkpoint(c['initial_checkpoint'],c,interface(c))
    if c.get('initial_actor_checkpoint'):
        sft_actor_checkpoint(c['initial_actor_checkpoint'], c['policy'])
    return c


def validate_config(c):
    c.setdefault('initial_actor_checkpoint', None)
    if c['initial_actor_checkpoint'] is not None:
        if c['role'] != 'survival-task':
            raise ValueError('Only Task supports SFT actor initialization')
        if c.get('initial_checkpoint'):
            raise ValueError('SFT actor initialization and PPO initial_checkpoint are mutually exclusive')
        local_path(c['initial_actor_checkpoint'])
    c['thinking_reward_model'] = scorer_settings(c.get('thinking_reward_model'))
    c['task_reward_accounting'] = task_reward_settings(c.get('task_reward_accounting'))
    c['progress_rewards'] = progress_reward_settings(c.get('progress_rewards'))
    c['local_map'] = map_settings(c.get('local_map'))
    c['runtime_hints'] = hint_settings(c.get('runtime_hints'))
    if 'interrupts' in c:
        if c['interrupts'] is None: raise ValueError('interrupts must be an object')
        c['interrupts'] = interrupt_settings(c['interrupts'])
    if c['role'] not in ('survival-thinking', 'survival-task') or c['algorithm']['name'] != 'ppo' or c['split'] != 'train':
        raise ValueError('Only survival Task/Thinking PPO train is supported')
    if c['group_size'] != 1 or c['algorithm']['normalize_advantages']:
        raise ValueError('Survival PPO uses one trajectory per world and unnormalized critic advantages')
    if 'task_turn_budget' in c and 'fragment_decisions' in c:
        raise ValueError('Use fragment_decisions instead of the legacy task_turn_budget')
    c['fragment_decisions'] = c.pop('task_turn_budget', c.get('fragment_decisions', 8))
    c.setdefault('task_max_decisions', 64); c.setdefault('task_max_seconds', 600)
    c.setdefault('max_worlds', c['max_groups'])
    for key in ('max_groups', 'max_run_seconds', 'episode_seconds', 'max_turns',
                'fragment_decisions', 'task_max_decisions', 'task_max_seconds', 'max_worlds'):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(key+' must be a positive integer')
    c.setdefault('world_concurrency', 1)
    workers(c)
    if c['reward_source'] != 'harness/game_progress.py':
        raise ValueError('Use the Harness global reward')
    c['policy'] = read_policy(c['policy'])
    if c['role'] == 'survival-thinking':
        c['task_policy'] = read_policy(c['task_policy'])
    else:
        c['thinking_policy'] = read_policy(c['thinking_policy'])
        c['interrupt_policy'] = read_policy(c['interrupt_policy'])
        if c.get('task_adapter'):
            raise ValueError('Task training starts a fresh actor/critic; an existing Task adapter requires a full resume')
    if c.get('interrupts', {}).get('enabled'):
        if not c.get('interrupt_policy'): raise ValueError('Event interrupts require an explicit frozen interrupt_policy')
        c['interrupt_policy'] = read_policy(c['interrupt_policy'])
    elif c.get('interrupt_policy'):
        c['interrupt_policy'] = read_policy(c['interrupt_policy'])
    read_algorithm(c['algorithm'], 1)
    e=json.loads(local_path(c['environment']).read_text())
    if not e['runtime'].get('respawn_on_death') or e['runtime']['stop_on_damage']:
        raise ValueError('Natural survival requires respawn and continued operation after damage')
    return c


def controller(command, lock_fd=None, *, instance=10, port=None):
    args = [sys.executable, str(ROOT/'scripts/baseline_fixture.py'), command]
    if lock_fd is not None: args.extend(['--lock-fd', str(lock_fd)])
    env = {**os.environ, 'AIMC_INSTANCE': str(instance), 'AIMC_MINECRAFT_VERSION': MINECRAFT_VERSION}
    if port is not None: env['AIMC_SERVER_PORT'] = str(port)
    return subprocess.run(args, pass_fds=() if lock_fd is None else (lock_fd,),
        cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=150)


def prepare_server(seed, *, level_name=None, lock_fd=None, instance=10, port=None, checkpoint=None):
    server=ROOT/('servers/aimc-'+MINECRAFT_VERSION+('' if instance == 0 else '-'+str(instance)))
    port = 25565+instance if port is None else port
    # Check ownership before changing properties. A pre-existing tmux server
    # must never be stopped merely because a new collector selected its slot.
    controller('assert-stopped', lock_fd, instance=instance, port=port)
    server.mkdir(parents=True, exist_ok=True)
    if not (server/'eula.txt').exists():
        candidates = [ROOT/'servers/aimc-1.20.4-10/eula.txt', ROOT/'servers/aimc-1.20.4-9/eula.txt']
        candidates += sorted((ROOT/'servers').glob('aimc-*/eula.txt'))
        consent = next((p for p in candidates if p.is_file() and 'eula=true' in p.read_text().splitlines()), None)
        if consent is None:
            raise ValueError('Missing prior Minecraft EULA consent in the project server assets')
        shutil.copy2(consent, server/'eula.txt')
    # A unique level preserves old versions, repeated seeds and previous runs.
    level=level_name or f'seed-{seed}-'+uuid.uuid4().hex
    if not level or Path(level).name != level or level in ('.', '..'):
        raise ValueError('level_name must be a simple directory name')
    if (server/level).exists():
        raise ValueError('Training seed world already exists; refusing to reuse or replace it')
    path=server/'server.properties'
    props=path.read_text().splitlines() if path.exists() else []
    replacements={'level-name':level,'level-seed':str(seed),'gamemode':'survival','difficulty':'normal',
        'server-ip':'127.0.0.1','server-port':str(port),'enable-rcon':'false','online-mode':'false',
        'spawn-protection':'0','view-distance':'4','simulation-distance':'4','max-players':'2'}
    props=[f'{line.split("=",1)[0]}={replacements.pop(line.split("=",1)[0])}'
           if '=' in line and line.split('=',1)[0] in replacements else line for line in props]
    props.extend(f'{k}={v}' for k,v in replacements.items())
    if checkpoint:
        permission = next((line for line in props if line.startswith('function-permission-level=')),
                          'function-permission-level=2')
        props = [line for line in props if not line.startswith('function-permission-level=')]
        props.append('function-permission-level=3')
        shutil.copytree(checkpoint.directory/'world', server/level)
        install_startup_freeze(server/level)
    path.write_text('\n'.join(props)+'\n')
    try:
        controller('start', lock_fd, instance=instance, port=port)
    finally:
        if checkpoint:
            # The running worker has already read the bootstrap permission.
            # Keep the slot's original setting for subsequent worlds.
            lines = path.read_text().splitlines()
            restored = [permission if line.startswith('function-permission-level=') else line for line in lines]
            path.write_text('\n'.join(restored)+'\n')
    return level


def interface(c):
    prompts={m.value:coordinate_prompt((ROOT/f'configs/harness/prompts/{m.value}.txt').read_text().strip(), m.value) for m in Mode}
    tools = TOOLS
    contract={'version':'survival-role-fragments-world-v7','goal':c['goal'],'prompts':prompts,
              'coordinates':coordinate_contract(),
              'model_interface_sha256':world_model_interface_sha256(),
              'task_conditions':CONDITION_VERSION,
              'task_return':TASK_RETURN_VERSION,
              'controller_assistance':assisted(c),
              'runtime_hints':hint_contract(c.get('runtime_hints')),
              'actor_initialization':ACTOR_INITIALIZATION_VERSION,
              'credit_assignment':PPO_CREDIT_VERSION,
              'protocol_sources_sha256':{name:digest(ROOT/name) for name in
                  ('harness/task_conditions.py', 'training/task_rewards.py', 'harness/runtime_hints.py')},
              'external_reward_accounting':dict(version=REWARD_VERSION, status='not_connected',
                  config=task_reward_settings(c.get('task_reward_accounting'))),
              'progress_rewards':progress_reward_settings(c.get('progress_rewards')),
              'observation_encoding':ENTITY_OBSERVATION_VERSION,
              'nearby_blocks':dict(version=NEARBY_BLOCKS_VERSION, radius=NEARBY_BLOCKS_RADIUS),
              'local_map':map_settings(c.get('local_map')), 'local_map_format':LOCAL_MAP_VERSION,
              'tools':tools,'switch_tools':{m.value:switch_tool(m) for m in Mode},
              'thinking_enabled':True,
              'role_reasoning':dict(thinking=True, task=True, interrupt=False),
              'reward':'Harness global_progress deltas only',
              'reward_source_sha256':digest(local_path(c['reward_source'])),
              'role':c['role'],'policy':c['policy'],
              'peers':{k:c[k] for k in ('task_policy','thinking_policy','interrupt_policy') if k in c},
              'peer_adapters':{k:digest(local_path(c[k])/'adapter_model.safetensors')
                  for k in ('task_adapter','thinking_adapter','interrupt_adapter') if c.get(k)},
              'bootstrap':'same-role pending decision; Task return terminal, collection cutoff bootstraps',
              'discount':'per model decision; elapsed game time recorded separately',
              'update_scheduling':'owned world tick freeze, save, update, continue; pause time reported separately',
              'fragment_decisions':c['fragment_decisions'],'task_max_decisions':c['task_max_decisions'],
              'task_max_seconds':c['task_max_seconds']}
    if c.get('interrupts', {}).get('enabled'):
        contract.update(version='survival-role-fragments-interrupt-world-v7', interrupts=c['interrupts'],
                        interrupt_semantics='attributed-events; drained tool chains; private suspended context; deferred scoring')
    if c['role'] == 'survival-thinking':
        contract.update(version=contract['version']+'-thinking-prefix-v1',
            external_reward_accounting=dict(version=REWARD_VERSION, status='required_external_scorer',
                config=task_reward_settings(c.get('task_reward_accounting')),
                scorer=dict(protocol=SCORER_PROTOCOL, evidence_version=EVIDENCE_VERSION,
                    prompt_sha256=PROMPT_SHA256, configuration=scorer_settings(c.get('thinking_reward_model')))),
            reward='external per Thinking decision allocations, fixed minute costs, invalid decision penalty',
            bootstrap='retained completed-Task prefix is the reward unit; terminal zero',
            update_scheduling=THINKING_SEGMENT_VERSION+': unchanged behavior, select prefix, score, update',
            collection_limits=dict(episode_seconds=c['episode_seconds'], max_turns=c['max_turns']))
    if c['role'] == 'survival-thinking' and c.get('thinking_reward_source') == ADVANCEMENT_MODE:
        contract['reward'] = 'Each newly completed native non-recipe advancement gives its Thinking interval +1, minus program costs'
        contract['external_reward_accounting'] = dict(status='not_used', source=ADVANCEMENT_MODE,
            config=task_reward_settings(c.get('task_reward_accounting')))
    if c['role'] == 'survival-thinking':
        contract['protocol_sources_sha256'].update({name:digest(ROOT/name) for name in
            ('training/thinking_segments.py', 'training/reward_evidence.py', 'training/reward_scorer.py')})
    if concurrency(c) > 1:
        contract['parallel_sampling'] = dict(version='parallel-world-rounds-v1',
            world_concurrency=concurrency(c), policy_version='fixed throughout each sampling round',
            update='all worlds finish collection and scoring before one PPO batch update',
            hf_execution='process-wide serialized model execution')
    # Frozen peer weights change between alternating stages. Keep a separate
    # identity for the role's own training contract, without weakening resume.
    role_contract = {k:v for k,v in contract.items() if k not in ('peers', 'peer_adapters')}
    contract['role_sha256'] = hashlib.sha256(json.dumps(role_contract,sort_keys=True).encode()).hexdigest()
    contract['sha256']=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()
    return contract


def stage_checkpoint(directory, c, contract):
    """Validate a stage source offline; peers may have advanced since it was saved."""
    directory = local_path(str(directory))
    record = json.loads((directory/'checkpoint.json').read_text())
    if record.get('schema_version') != 2 or record.get('credit_assignment') != PPO_CREDIT_VERSION:
        raise ValueError('Stage initialization requires a complete decision-PPO checkpoint')
    saved = record['config']
    if saved['role'] != c['role']:
        raise ValueError('Stage checkpoint belongs to a different role')
    if saved.get('role_interface_sha256') != contract['role_sha256']:
        raise ValueError('Stage checkpoint role interface differs or was not recorded')
    if saved['algorithm'] != c['algorithm'] or saved['optimizer'] != c['optimizer']:
        raise ValueError('Stage checkpoint optimizer/algorithm settings differ')
    for name in ('adapter/adapter_model.safetensors', 'adapter/value_head.pt', 'optimizer.pt'):
        if digest(directory/name) != record['artifacts_sha256'].get(name):
            raise ValueError('Stage checkpoint artifact mismatch: '+name)
    return record


def initialize_stage(directory, policy, optimizer, c, contract):
    """Continue one role's training state with fresh trajectories and new peers."""
    record = stage_checkpoint(directory,c,contract)
    import torch
    directory = local_path(str(directory))
    policy.load_training_adapter(directory/'adapter')
    optimizer.load_state_dict(torch.load(directory/'optimizer.pt', map_location='cpu', weights_only=True))
    if policy.version != record['policy_version']:
        raise ValueError('Stage checkpoint policy version differs')
    # The new stage's configured seed controls sampling; no old world, pending
    # request, trajectory, or RNG stream is resumed here.
    provenance = dict(mode='ppo_stage_continuation', checkpoint=str(directory.relative_to(ROOT)),
        checkpoint_manifest_sha256=digest(directory/'checkpoint.json'), policy_version=policy.version,
        actor='restored', critic='restored', optimizer='restored', rng='stage_seed')
    origin = record.get('initialization', record.get('base', {}).get('training_initialization', {}))
    if origin.get('mode') == ACTOR_INITIALIZATION_VERSION:
        provenance['actor_origin'] = origin
    elif origin.get('actor_origin'):
        provenance['actor_origin'] = origin['actor_origin']
    policy.metadata['training_initialization'] = provenance
    return provenance


def initialize_actor(directory, policy, optimizer, c):
    """Warm-start Task actor; the PPO critic and optimizer remain fresh."""
    if c['role'] != 'survival-task' or c.get('initial_checkpoint'):
        raise ValueError('SFT actor initialization requires Task without a PPO checkpoint')
    sft_actor_checkpoint(directory, c['policy'])
    if optimizer.state:
        raise ValueError('SFT actor initialization requires a fresh PPO optimizer')
    return policy.load_sft_actor(local_path(str(directory)))


class SurvivalWorld:
    """One owned server world and game connection across any number of fragments."""
    def __init__(self, c, policies, directory, index, deadline, contract, *, lock_fd=None):
        self.c, self.policies, self.directory = c, policies, directory
        self.index, self.deadline, self.contract = index, deadline, contract
        self.game, self.events, self.collector = None, None, None
        self.frozen = False; self.pause_started = None; self.pause_seconds = 0.
        self.level = None
        self.server_owned = False
        self.lock_fd = lock_fd
        self.final_progress = None
        self.closed = False
        self.start = RolloutStart()
        self.checkpoint_store = None
        self.seen_advancements, self.seen_bottlenecks = set(), set()
        self.worker = workers(c)[index % concurrency(c)] if c.get('environment') else None

    def world_seed(self):
        if self.start.checkpoint:
            return self.start.checkpoint.state['world_seed']
        return self.c['world_seed_start']+self.index

    def prepare_world(self, seed):
        return prepare_server(seed, lock_fd=self.lock_fd, instance=self.worker['instance'], port=self.worker['port'],
                              checkpoint=self.start.checkpoint)

    def log(self, kind, data):
        self.events.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), type=kind, data=data),
                                     ensure_ascii=False)+'\n'); self.events.flush()

    async def command(self, command, expected):
        """Accept only a fresh console acknowledgement from the dedicated server."""
        latest = Path(self.worker['server_directory'])/'logs/latest.log'
        offset = latest.stat().st_size
        def send():
            subprocess.run(['tmux','send-keys','-t',self.worker['session']+':0','-l',command], check=True, capture_output=True)
            subprocess.run(['tmux','send-keys','-t',self.worker['session']+':0','Enter'], check=True, capture_output=True)
        await asyncio.to_thread(send)
        until = min(self.deadline, time.monotonic()+30)
        while time.monotonic() < until:
            with latest.open('rb') as stream:
                stream.seek(offset); response = stream.read().decode(errors='replace')
            for line in response.splitlines():
                if any(text in line if isinstance(text, str) else text.search(line) for text in expected):
                    return line
            await asyncio.sleep(.05)
        raise TransportError('server_ack_timeout', 'No fresh server acknowledgement for '+command)

    async def pause(self):
        if self.frozen: return
        # No old movement/tool may remain active when optimization begins.
        await self.game._post('/stop')
        await self.command('tick freeze', ['The game is frozen'])
        self.frozen = True; self.pause_started = time.monotonic()
        self.collector.clock.pause(); self.game.tracker.pause()
        await self.command('save-all flush', ['Saved the game'])
        self.log('training_world_paused', dict(level=self.level, reason='optimizer_update'))

    async def resume(self):
        if not self.frozen: return
        # Tick freeze is not assumed to stop every player-side effect. Refuse
        # continuation if the paused boundary's physical state drifted.
        current = await self.game.observe()
        saved = self.collector.runtime.pending_request['observation']
        for key in ('dimension','position','inventory','health','food','time_of_day',
                    'inventory_items','equipment','held_item','saturation','oxygen','effects','on_fire','xp_level','xp_progress'):
            if current.get(key) != saved.get(key):
                raise TransportError('paused_world_changed', 'World changed during optimizer pause: '+key)
        events = await self.game._post('/events', since=self.game.tracker.cursor, limit=1)
        if events['events']:
            raise TransportError('paused_world_changed', 'World emitted events during optimizer pause')
        await self.command('tick unfreeze', ['The game runs normally','The game is running'])
        paused = time.monotonic()-self.pause_started
        self.pause_seconds += paused; self.frozen = False
        self.game.tracker.resume(); self.collector.clock.resume()
        self.log('training_world_resumed', dict(level=self.level, optimizer_pause_seconds=paused))

    async def native_time(self):
        times = {}
        for key in ('gametime', 'daytime'):
            line = await self.command('time query '+key, ['The time is '])
            times[key] = int(re.search(r'The time is (\d+)', line).group(1))
        return times

    async def advancement_ids(self):
        try:
            result = await self.game._post('/advancements', status='completed', include_recipes=False)
        except HarnessError as error:
            if error.code == 'not_ready':
                return None
            raise
        if not result.get('ready', True):
            return None
        return {entry['id'] for entry in result['advancements'] if is_game_advancement(entry['id'])}

    async def settled_action(self, runtime):
        completed = await self.advancement_ids()
        if completed is None:
            return
        advancements = completed-self.seen_advancements
        if not advancements:
            if not (self.checkpoint_store.predicates.keys()-self.seen_bottlenecks):
                return
            inventory = await self.game._request('GET', '/inventory')
            if not self.checkpoint_store.bottlenecks(inventory, completed, self.seen_bottlenecks):
                return
        await self.capture_world_checkpoint(runtime)

    async def capture_world_checkpoint(self, runtime, *, initial=False):
        status = await self.game._request('GET', '/status')
        if not status['ready'] or status['busy']:
            if initial: raise RuntimeError('Initial checkpoint requires an idle connected world')
            return
        await self.game.stop_action()
        await self.command('tick freeze', ['The game is frozen'])
        self.collector.clock.pause()
        self.game.tracker.pause()
        try:
            observation = await self.game.observe()
            completed = await self.advancement_ids()
            if completed is None:
                raise TransportError('checkpoint_advancements', 'Native advancements unavailable while frozen')
            advancements = completed-self.seen_advancements
            bottlenecks = set(self.checkpoint_store.bottlenecks(dict(items=observation['inventory_items'],
                armor=observation['equipment'], offhand=observation['offhand_item'], item_tags=observation['item_tags'],
                enchantment_tags=observation['enchantment_tags']),
                completed, self.seen_bottlenecks))
            if not initial and not advancements and not bottlenecks:
                return
            manager = self.collector.options.interrupts
            if manager:
                await manager.poll()
                runtime.interrupt_state = manager.snapshot()
            # Peek on a duplicate reward tracker so normal collection can
            # still attribute this action's events through its original cursor.
            live_tracker = self.game.tracker
            self.game.tracker = GameProgress.restore(live_tracker.snapshot())
            try:
                await self.game.progress()
                baseline = self.game.tracker.snapshot()
            finally:
                self.game.tracker = live_tracker
            time_state = await self.native_time()
            observation['time_of_day'] = time_state['daytime']
            await self.command('save-off', ['Automatic saving is now disabled'])
            try:
                await self.command('save-all flush', ['Saved the game'])
                source = self.start.provenance()
                state = dict(collector=collector_state(self.collector), game_progress=baseline,
                    observation=observation, native_time=time_state, world_seed=self.world_seed(),
                    minecraft_version=MINECRAFT_VERSION, source_world=self.level,
                    origin_world=source.get('origin_world', self.level), parent_checkpoint=source.get('checkpoint_id'),
                    username=observation['username'], advancements=sorted(advancements), bottlenecks=sorted(bottlenecks),
                    seen_advancements=sorted(self.seen_advancements | advancements),
                    seen_bottlenecks=sorted(self.seen_bottlenecks | bottlenecks))
                source_level = Path(self.worker['server_directory'])/self.level
                capture = asyncio.create_task(asyncio.to_thread(self.checkpoint_store.capture, source_level, state))
                checkpoint = await finish(capture)
            finally:
                await self.command('save-on', ['Automatic saving is now enabled'])
            self.seen_advancements.update(advancements)
            self.seen_bottlenecks.update(bottlenecks)
            self.log('world_checkpoint_saved', RolloutStart('captured', checkpoint).provenance() |
                dict(advancements=sorted(advancements), bottlenecks=sorted(bottlenecks)))
            return checkpoint
        finally:
            await self.command('tick unfreeze', ['The game runs normally','The game is running'])
            self.game.tracker.resume()
            self.collector.clock.resume()

    async def open(self):
        from harness.native_item_predicates import prepare
        await prepare()
        self.directory.mkdir(exist_ok=False)
        self.events = (self.directory/'events.jsonl').open('x')
        if self.start.checkpoint and self.start.checkpoint.state['minecraft_version'] != MINECRAFT_VERSION:
            raise ValueError('Checkpoint Minecraft version differs')
        seed = self.world_seed()
        # Join preparation on cancellation: cancelling an asyncio waiter does
        # not terminate its subprocess/thread or release its inherited lock.
        task = asyncio.create_task(asyncio.to_thread(self.prepare_world, seed))
        try:
            self.level = await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try: await asyncio.shield(task)
                except asyncio.CancelledError: pass
            if task.exception() is None:
                self.level = task.result(); self.server_owned = True
            raise
        self.server_owned = True
        environment = json.loads(local_path(self.c['environment']).read_text())
        checkpoint = self.start.checkpoint
        source = checkpoint.state if checkpoint else None
        username = source['username'] if source else self.worker['username']
        environment['server'].update(port=self.worker['port'], username=username)
        environment_path = self.directory/'environment.json'
        environment_path.write_text(json.dumps(environment, indent=2)+'\n')
        self.log('world_worker', self.worker)
        self.game = await GameClient.start(environment_path, self.directory/'game-events.jsonl',
                                           timeout=110, local_only=True, local_map=self.contract['local_map'])
        self.game.tracker = GameProgress(self.contract['progress_rewards'])
        initial = (await self.game.rpc('connect'))['observation']
        if not source and (initial['inventory'] or initial['health'] != 20 or not initial['connected']):
            raise ValueError('Natural world did not start with empty inventory and full health')
        async def execute(call, args):
            result = await self.game.execute(call, args); self.log('game_tool_result', result)
            return feedback(result, True)
        async def progress():
            return await self.game.progress(finalize=bool(self.collector and self.collector.world_done))
        modes = {m:ModeOptions(model=None, prompt=self.contract['prompts'][m.value],
            tools=[t for t in self.contract['tools'] if t['name'] == 'query_recipe'] if m == Mode.THINKING else self.contract['tools'] if m == Mode.TASK else
                [t for t in self.contract['tools'] if t['name'] in ('observe','navigate','equip','use_item','attack_entity','ranged_attack')],
            execute=execute, observe=self.game.observe) for m in Mode}
        options = HarnessOptions(modes=modes, initial_mode=Mode.THINKING, max_turns=self.c['max_turns']+1,
            history_turns=2, max_context_chars=self.c.get('max_context_chars', 24000),
            run_timeout_seconds=max(1,self.deadline-time.monotonic()-30), log=self.log, progress=progress,
            coordinate_binding=True, runtime_hints=self.c.get('runtime_hints'), controller_assistance=assisted(self.c))
        def task_context():
            return self.collector.tasks.interrupt_context() if self.collector else None
        options.interrupts = configured_manager(self.game, self.c.get('interrupts'), context=task_context, log=self.log)
        self.collector = self.make_collector(options)
        if source:
            self.collector.clock.pause()
            await self.restore_branch(source, initial)
        else:
            self.seen_advancements.update(self.game.tracker.actual_advancements or [])
        if self.checkpoint_store:
            options.settled_action = self.settled_action
        self.log('natural_world_started', dict(level=self.level, seed=seed, worker=self.worker,
            game_api_url=getattr(self.game, 'base_url', None), initial_observation=initial,
            **({'start': self.start.provenance()} if self.checkpoint_store or source else {})))

    async def restore_branch(self, source, initial):
        persisted = ('username','dimension','position','inventory','inventory_items','equipment','held_item',
                     'health','food','saturation','xp_level','xp_progress')
        for key in persisted:
            if initial[key] != source['observation'][key]:
                raise ValueError('Checkpoint player state differs after reconnect: '+key)
        if await self.native_time() != source['native_time']:
            raise ValueError('Checkpoint native game time differs after restart')
        completed = await self.advancement_ids()
        if completed != set(source['seen_advancements']):
            raise ValueError('Checkpoint native advancement baseline differs after reconnect')
        await self.command('function aimc:restore_rules', ['Running function aimc:restore_rules'])
        await self.command('datapack disable "file/aimc-restore"', [re.compile(r'Loaded \d+ advancements$')])
        path = Path(self.worker['server_directory'])/self.level/'datapacks/aimc-restore'
        await asyncio.to_thread(shutil.rmtree, path)
        await self.game.rpc('progress', baseline=True)
        tracker = self.game.tracker
        tracker.credited.update(source['game_progress']['credited'])
        branch_collector(self.collector, source['collector'], initial, tracker.cursor)
        self.seen_advancements.update(source['seen_advancements'])
        self.seen_bottlenecks.update(source['seen_bottlenecks'])
        await self.command('tick unfreeze', ['The game runs normally','The game is running'])
        self.collector.clock.elapsed = 0.
        self.collector.clock.resume()

    def make_collector(self, options):
        mode = Mode.THINKING if self.c['role'] == 'survival-thinking' else Mode.TASK
        def stop():
            if time.monotonic() >= self.deadline-120: return 'run_budget'
            episode_seconds = BRANCH_SECONDS if self.start.checkpoint else self.c['episode_seconds']
            if self.collector.clock.now() >= episode_seconds: return 'world_time_budget'
            if self.collector.runtime.turns - getattr(self.collector, 'turn_start', 0) >= self.c['max_turns']:
                return 'world_turn_budget'
            return None
        return FragmentCollector(options, self.policies, mode, self.c['goal'], self.contract['sha256'],
            decisions=self.c['fragment_decisions'], world_id=self.level, seed=self.c['seed']+self.index*100000,
            task_max_decisions=self.c['task_max_decisions'], task_max_seconds=self.c['task_max_seconds'],
            pause=self.pause, stop=stop, finish_action_after_time_budget=True,
            generation_budget=lambda:max(1,min(110,self.deadline-time.monotonic()-120)))

    def snapshot(self):
        value = self.collector.snapshot()
        value.update(level_name=self.level, world_seed=self.world_seed(),
                     game_progress=self.game.tracker.snapshot(),
                     world_restore_requirement='same saved world and Agent API event stream; verify live observation before restore',
                     optimizer_pause_seconds=self.pause_seconds)
        return value

    async def restore(self, value):
        """Restore at the same quiescent world/HTTP event stream, never a fresh reset."""
        if not self.frozen or value['level_name'] != self.level:
            raise ValueError('Restore requires the same paused world')
        if value['game_progress']['cursor'] != self.game.tracker.cursor:
            raise ValueError('Agent API event stream changed; restore it before continuing')
        observation = await self.game.observe()
        self.collector.restore(value, live_observation=observation)
        from harness.game_progress import GameProgress
        self.game.tracker = GameProgress.restore(value['game_progress'])
        self.pause_seconds = value['optimizer_pause_seconds']

    async def close(self):
        if self.closed: return
        self.closed = True
        try:
            if self.game:
                self.final_progress = await self.game.progress(finalize=True)
                self.log('natural_world_finished', dict(level=self.level, progress=self.final_progress,
                    optimizer_pause_seconds=self.pause_seconds +
                        (time.monotonic()-self.pause_started if self.frozen else 0.),
                    game_seconds=self.collector.clock.now() if self.collector else None))
        finally:
            try:
                if self.game: await self.game.close()
            finally:
                try:
                    if self.server_owned:
                        await asyncio.to_thread(controller, 'stop', self.lock_fd,
                            instance=self.worker['instance'], port=self.worker['port'])
                        self.server_owned = False
                finally:
                    if self.events: self.events.close()


async def train_thinking_segments(c, policies, optimizer, out, manifest, contract, deadline, *, scorer, lock_fd=None):
    """Save fragments without updates; score and update one retained prefix."""
    if c.get('thinking_reward_source') != ADVANCEMENT_MODE:
        require_scorer(scorer)
    policy = policies[Mode.THINKING]
    def save(): (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
    group = 0
    for world_index in range(c['max_worlds']):
        if group >= c['max_groups'] or time.monotonic()+300 >= deadline: break
        world = SurvivalWorld(c, policies, out/f'world-{world_index:04d}', world_index, deadline, contract, lock_fd=lock_for(lock_fd, world_index % concurrency(c)))
        collection_error, applied, closed = None, 0, False
        entry = dict(world_index=world_index, status='collecting', policy_version=policy.version)
        manifest.setdefault('worlds', []).append(entry); save()
        try:
            await world.open()
            while True:
                try:
                    await world.resume()
                    fragment = await world.collector.collect()
                    write(world.directory/f"fragment-{fragment['fragment_index']:04d}.json", fragment)
                    if world.collector.world_done: break
                except WorldBoundary as boundary:
                    entry['collection_reason'] = str(boundary)
                    break
                except (TransportError, subprocess.SubprocessError) as error:
                    collection_error = error
                    entry['collection_reason'] = getattr(error, 'code', type(error).__name__)
                    world.collector.tasks.finish('infrastructure_failure', entry['collection_reason'])
                    break
                except HarnessError as error:
                    if error.code != 'run_budget': raise
                    entry['collection_reason'] = 'run_budget'
                    world.collector.tasks.finish('world_truncated', 'run_budget')
                    break
            entry.setdefault('collection_reason', world.collector.stop_reason or 'world_finished')
            world.collector.retain_thinking_tail()
            # Scoring sees a fixed completed collection, including a failed
            # game's cleanup. Finalize-only events stay in raw tail artifacts.
            try:
                await world.close()
            except (TransportError, subprocess.SubprocessError) as error:
                collection_error = collection_error or error
                entry['cleanup_error'] = repr(error)
            finally:
                closed = True
                world.collector.clock.pause()
            if world.final_progress:
                world.collector.tasks.progress_events(world.final_progress.get('events', []))
            write(world.directory/'raw-segment.json', dict(eligible_for_update=False,
                collection_reason=entry['collection_reason'], collection_error=repr(collection_error) if collection_error else None,
                steps=world.collector.thinking_steps, fragment=world.collector.fragment,
                harness=world.collector.runtime.snapshot(), task=world.collector.tasks.current,
                logical_tasks=world.collector.tasks.records, raw_progress_events=world.collector.tasks.raw_progress_events,
                decision_evidence=world.collector.decision_evidence, final_progress=world.final_progress))
            entry['phase'] = 'behavior_scoring'
            score_behavior_samples(world.collector)
            # Keep filled original behavior statistics for excluded tails too.
            write(world.directory/'behavior-samples.json', world.collector.thinking_steps)
            entry['phase'] = 'prefix_selection'
            episode = retained_episode(world.collector, collection_reason=entry['collection_reason'])
            directory = out/f'group-{group:04d}'; directory.mkdir()
            write(directory/'episode.json', episode)
            entry['phase'] = 'advancement_scoring' if c.get('thinking_reward_source') == ADVANCEMENT_MODE else 'external_scoring'
            await score_retained_episode(episode, c, scorer, directory, write)
            write(directory/'episode.json', episode)
            entry['phase'] = 'ppo_update'
            update = update_group(policy, optimizer, [episode], c['optimizer'], deadline, c['algorithm'], seed=c['seed']+group)
            applied = update['optimizer_steps']
            result = dict(group=group, world_index=world_index, level_name=world.level,
                reward=episode['reward'], decisions=len(episode['steps']), reason=episode['reason'],
                selection=episode['selection'], terminal_for_learning=True, bootstrap_value=0.,
                policy_version_after=policy.version, checkpoint_status='saving', **update)
            manifest['groups'].append(result); manifest['optimizer_steps'] += applied; save()
            write(directory/'result.json', result)
            entry['phase'] = 'checkpoint'
            save_checkpoint(directory, policy, optimizer, c, contract['sha256'], group+1)
            result['checkpoint_status'] = 'complete'; entry['status'] = 'updated'; save(); applied = 0
            group += 1
            print(json.dumps(result), flush=True)
            if collection_error: raise collection_error
            if entry['collection_reason'] == 'run_budget': break
        except BaseException as error:
            entry.update(status='no_trainable_data' if isinstance(error, NoTrainablePrefix) else 'failed', error=repr(error))
            manifest['applied_optimizer_steps_before_error'] = getattr(error, 'applied_optimizer_steps', applied)
            manifest['policy_version_after_error'] = policy.version
            manifest['update_state_uncertain'] = getattr(error, 'update_state_uncertain', False)
            if world.collector:
                write(world.directory/'interrupted-state.json', dict(eligible_for_update=False,
                    resumable_checkpoint=False, fragment=world.collector.fragment,
                    steps=world.collector.thinking_steps, harness=world.collector.runtime.snapshot(),
                    task=world.collector.tasks.current, logical_tasks=world.collector.tasks.records,
                    raw_progress_events=world.collector.tasks.raw_progress_events))
            save()
            raise
        finally:
            if not closed: await world.close()
    manifest['policy_version_final'] = policy.version


async def train_fragments(c, policies, optimizer, out, manifest, contract, deadline, *, lock_fd=None, scorer=None):
    if concurrency(c) > 1:
        from training.parallel_survival import train
        return await train(c, policies, optimizer, out, manifest, contract, deadline, lock_fd=lock_fd, scorer=scorer)
    if c['role'] == 'survival-thinking':
        return await train_thinking_segments(c, policies, optimizer, out, manifest, contract, deadline,
                                            scorer=scorer, lock_fd=lock_fd)
    active = Mode.THINKING if c['role'] == 'survival-thinking' else Mode.TASK
    policy = policies[active]
    def save(): (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    group = 0
    for world_index in range(c['max_worlds']):
        if group >= c['max_groups'] or time.monotonic()+300 >= deadline: break
        world = SurvivalWorld(c, policies, out/f'world-{world_index:04d}', world_index, deadline, contract, lock_fd=lock_for(lock_fd, world_index % concurrency(c)))
        applied = 0
        try:
            await world.open()
            while group < c['max_groups'] and time.monotonic()+120 < deadline:
                await world.resume()
                try:
                    episode = await world.collector.collect()
                except WorldBoundary as boundary:
                    (world.directory/'partial-fragment.json').write_text(json.dumps(dict(
                        eligible_for_update=False, reason=str(boundary), fragment=world.collector.fragment,
                        harness=world.collector.runtime.snapshot(), task=world.collector.tasks.current,
                        logical_tasks=world.collector.tasks.records,
                        raw_progress_events=world.collector.tasks.raw_progress_events), ensure_ascii=False)+'\n')
                    break
                directory = out/f'group-{group:04d}'; directory.mkdir()
                (directory/'episode.json').write_text(json.dumps(episode, ensure_ascii=False)+'\n')
                applied = 0
                update = update_group(policy, optimizer, [episode], c['optimizer'], deadline, c['algorithm'], seed=c['seed']+group)
                applied = update['optimizer_steps']
                result = dict(group=group, world_index=world_index, level_name=world.level,
                    task_id=episode.get('logical_task_id'), reward=episode['reward'],
                    decisions=len(episode['steps']), reason=episode['reason'],
                    terminal_for_learning=episode['terminal_for_learning'], bootstrap_value=episode['bootstrap_value'],
                    policy_version_after=policy.version, checkpoint_status='saving', **update)
                manifest['groups'].append(result); manifest['optimizer_steps'] += applied; save()
                (directory/'result.json').write_text(json.dumps(result, indent=2)+'\n')
                save_checkpoint(directory, policy, optimizer, c, contract['sha256'], group+1,
                                continuation=world.snapshot())
                result['checkpoint_status'] = 'complete'; save(); applied = 0
                group += 1
                print(json.dumps(result), flush=True)
                if world.collector.world_done: break
        except BaseException as error:
            manifest['applied_optimizer_steps_before_error'] = getattr(error, 'applied_optimizer_steps', applied)
            manifest['policy_version_after_error'] = policy.version
            manifest['update_state_uncertain'] = getattr(error, 'update_state_uncertain', False)
            if world.collector:
                world.collector.tasks.finish('infrastructure_failure', getattr(error, 'code', type(error).__name__))
                (world.directory/'interrupted-state.json').write_text(json.dumps(dict(
                    eligible_for_update=False, resumable_checkpoint=False,
                    fragment=world.collector.fragment, harness=world.collector.runtime.snapshot(),
                    task=world.collector.tasks.current, logical_tasks=world.collector.tasks.records,
                    raw_progress_events=world.collector.tasks.raw_progress_events), ensure_ascii=False)+'\n')
            raise
        finally:
            await world.close()
    manifest['policy_version_final'] = policy.version


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['validate','train']);p.add_argument('--config',required=True)
    p.add_argument('--output');args=p.parse_args()
    c=load_config(args.config);contract=interface(c)
    if args.command=='validate':
        print(json.dumps(dict(valid=True,role=c['role'],algorithm=c['algorithm'],
            fragment_decisions=c['fragment_decisions'],task_max_decisions=c['task_max_decisions'],
            task_max_seconds=c['task_max_seconds'],max_fragments=c['max_groups'],max_worlds=c['max_worlds'],world_concurrency=c['world_concurrency'],
            max_seconds=c['max_run_seconds'])));return
    if not args.output: raise ValueError('--output is required')
    scorer = configured_scorer(c)
    out=Path(args.output).resolve()
    if out==ROOT/'runs' or not out.is_relative_to(ROOT/'runs'): raise ValueError('Use a fresh runs/ output')
    out.mkdir(exist_ok=False)
    c['role_interface_sha256'] = contract['role_sha256']
    (out/'resolved-config.json').write_text(json.dumps(c,indent=2)+'\n')
    from scripts.workspace import archive_sources,source_files
    hashes=archive_sources(out/'workspace-source.zip',source_files())
    m=dict(status='preparing',started_at_utc=datetime.now(timezone.utc).isoformat(),config=c,
       interface=contract,source_sha256=hashes,optimizer_steps=0,groups=[],
       gradient_boundary=c['role']+'_lora_and_value_head; all peers frozen',
       initialization='fresh LoRA and critic for active role; pinned peers')
    def save(): (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    save();started=time.monotonic();deadline=started+c['max_run_seconds']
    try:
        import torch
        from scripts.server_control import server_lock
        thinking_train=c['role']=='survival-thinking'
        with worker_locks(c) as lock_fd:
            if thinking_train:
                thinking=HFPolicy(c['policy'],c['seed'],trainable=True,with_value_head=True,enable_thinking=True)
                task=HFPolicy(c['task_policy'],c['seed'],trainable=False,enable_thinking=True,
                    adapter_dir=local_path(c['task_adapter']) if c.get('task_adapter') else None)
                interrupt=(HFPolicy(c['interrupt_policy'],c['seed'],trainable=False,
                    adapter_dir=local_path(c['interrupt_adapter']) if c.get('interrupt_adapter') else None)
                    if c.get('interrupt_policy') else task)
                if interrupt is task:
                    # Share the frozen weights while keeping Interrupt's decoding mode.
                    interrupt = copy.copy(task)
                    interrupt.enable_thinking = False
                    interrupt.metadata = {**task.metadata, 'thinking': False}
            else:
                task=HFPolicy(c['policy'],c['seed'],trainable=True,with_value_head=True,enable_thinking=True)
                thinking=HFPolicy(c['thinking_policy'],c['seed'],trainable=False,enable_thinking=True,
                    adapter_dir=local_path(c['thinking_adapter']) if c.get('thinking_adapter') else None)
                interrupt=HFPolicy(c['interrupt_policy'],c['seed'],trainable=False,
                    adapter_dir=local_path(c['interrupt_adapter']) if c.get('interrupt_adapter') else None)
            policies={Mode.THINKING:thinking,Mode.TASK:task,Mode.INTERRUPT:interrupt}
            active=thinking if thinking_train else task
            for peer in policies.values():
                if peer is not active and any(p.requires_grad for p in peer.model.parameters()):
                    raise ValueError('Peer role is not frozen')
            optimizer=torch.optim.AdamW(trainable_parameters(active),lr=c['optimizer']['learning_rate'])
            if c.get('initial_checkpoint'):
                m['initialization'] = initialize_stage(c['initial_checkpoint'],active,optimizer,c,contract)
            elif c.get('initial_actor_checkpoint'):
                m['initialization'] = initialize_actor(c['initial_actor_checkpoint'],active,optimizer,c)
            m.update(status='running',policies={mode.value:policy.metadata for mode,policy in policies.items()});save()
            asyncio.run(train_fragments(c,policies,optimizer,out,m,contract,deadline,lock_fd=lock_fd,scorer=scorer))
            m['status']='completed'
    except BaseException as error:
        import traceback
        m.update(status='interrupted' if isinstance(error,(KeyboardInterrupt,asyncio.CancelledError)) else 'failed',error=repr(error))
        (out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        m.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started);save()


if __name__=='__main__': main()
