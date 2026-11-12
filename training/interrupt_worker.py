"""Owned Minecraft worker for generated interrupt scenes and frozen collection."""
import asyncio
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

from harness.game import GameClient
from scripts.experiments.interrupt_screen import OwnedRuntime, ROOT
from training.interrupt_scenarios import MOBS, terrain, validate


def first_life_pack(server):
    """Latch authoritative kill totals on the server's first death tick.

    The tick containing death is the terminal game tick. No later respawn tick
    can modify these counters, even while Python finishes a model generation.
    Format 26 is read from the pinned official 1.20.4 server's version.json.
    """
    pack = server/'world/datapacks/aimc_interrupt'
    functions = pack/'data/aimc_interrupt/functions'
    functions.mkdir(parents=True)
    tags = pack/'data/minecraft/tags/functions'
    tags.mkdir(parents=True)
    (pack/'pack.mcmeta').write_text(json.dumps(dict(pack=dict(pack_format=26,
        description='AIMC private first-life kill counters')))+'\n')
    (tags/'tick.json').write_text(json.dumps(dict(values=['aimc_interrupt:tick']))+'\n')
    (functions/'copy.mcfunction').write_text(''.join(
        f'scoreboard players operation @s il_{mob} = @s ik_{mob}\n' for mob in MOBS))
    (functions/'tick.mcfunction').write_text(
        'execute as @a[scores={is_live=1}] run function aimc_interrupt:copy\n'
        'execute as @a[scores={is_live=1,is_deaths=1..}] run scoreboard players set @s is_live 0\n')


class ScenarioRuntime(OwnedRuntime):
    def __init__(self, directory, deadline, index, game_port, model_port, settings):
        super().__init__(directory, deadline)
        self.username = f'AIMCI{index:02d}'
        self.mob_types, self.model_port = MOBS, model_port
        self.server = directory / 'server'
        self.game_port, self.settings = game_port, settings
        self.environment_path = directory / 'environment.json'
        self.command_log = (directory / 'administrator-commands.jsonl').open('x')
        self.streams.append(self.command_log)
        self.kill_objective_prefix = 'il_'
        self.kill_counter_source = 'server_first_death_tick_latched_stats'

    def stats(self):
        # Same console batch as the subsequent reads: no extra barrier roundtrip.
        self.admin('function aimc_interrupt:tick')
        return super().stats()

    def freeze_stats(self):
        self.admin('function aimc_interrupt:tick')
        self.admin(f'scoreboard players set {self.username} is_live 0')

    def admin(self, command):
        self.command_log.write(json.dumps(dict(command=command))+'\n'); self.command_log.flush()
        self.java.stdin.write(command+'\n'); self.java.stdin.flush()

    def barrier(self, commands):
        import uuid
        marker = 'AIMC_BARRIER_'+uuid.uuid4().hex
        log = self.directory / 'minecraft-console.log'
        offset = log.stat().st_size
        for command in commands:
            self.admin(command)
        self.admin('say '+marker)
        def tail():
            with log.open('rb') as stream:
                stream.seek(offset)
                return stream.read().decode()
        self.ready(lambda: marker in tail(), self.java, 30)
        return tail()

    def require_offline(self):
        text = self.barrier(['list'])
        if 'There are 0 of a max of' not in text:
            raise RuntimeError('A player is still online; offline NBT reset was not attempted')

    async def wait_offline(self):
        for _ in range(30):
            try:
                self.require_offline(); return
            except RuntimeError:
                await asyncio.sleep(.2)
        raise RuntimeError('Player did not log out; no NBT file was modified')

    async def open_game(self, path):
        return await GameClient.start(self.environment_path, path, timeout=25, local_only=True)

    async def start_server(self):
        self.server.mkdir()
        first_life_pack(self.server)
        source = ROOT / 'servers/aimc-1.20.4-11'
        expected = 'c03fa6f39daa69ddf413c965a3a83084db746a7a138ce535a693293b5472d363'
        if hashlib.sha256((source/'server.jar').read_bytes()).hexdigest() != expected:
            raise ValueError('Minecraft JAR checksum differs')
        if 'eula=true' not in (source/'eula.txt').read_text().splitlines():
            raise ValueError('Missing prior EULA consent')
        shutil.copy2(source/'server.jar', self.server/'server.jar')
        shutil.copy2(source/'eula.txt', self.server/'eula.txt')
        properties = [f'server-port={self.game_port}', 'server-ip=127.0.0.1', 'online-mode=false',
            'level-name=world', 'level-seed=20261110', 'level-type=minecraft:flat', 'gamemode=survival',
            'difficulty=normal', 'max-players=1', 'spawn-protection=0', 'spawn-monsters=true',
            'spawn-animals=false', 'spawn-npcs=false', 'view-distance=4', 'simulation-distance=4',
            'generate-structures=false', 'enable-rcon=false']
        (self.server/'server.properties').write_text('\n'.join(properties)+'\n')
        config = json.loads((ROOT/'configs/text-interrupt-eval.json').read_text())
        config['server'].update(port=self.game_port, username=self.username)
        self.environment_path.write_text(json.dumps(config, indent=2)+'\n')
        self.java = self.start([str(ROOT/'.runtime/java17/bin/java'), '-XX:ActiveProcessorCount=2',
            '-Xms512M', '-Xmx2G', '-jar', 'server.jar', 'nogui'], 'minecraft-console.log',
            cwd=self.server, stdin=subprocess.PIPE, text=True)
        log = self.directory/'minecraft-console.log'
        self.ready(lambda: 'Done (' in log.read_text(), self.java)
        commands = ['gamerule doMobSpawning false', 'gamerule doDaylightCycle false',
            'gamerule doWeatherCycle false', 'gamerule randomTickSpeed 0', 'gamerule spawnRadius 0',
            'time set 18000', 'weather clear', 'forceload add -32 -32 32 32',
            *terrain('open')[0], 'setworldspawn 0 100 0']
        commands += [f'scoreboard objectives add ik_{mob} minecraft.killed:minecraft.{mob}' for mob in MOBS]
        commands += [f'scoreboard objectives add il_{mob} dummy' for mob in MOBS]
        commands += ['scoreboard objectives add is_deaths deathCount',
                     'scoreboard objectives add is_live dummy']
        enabled=self.barrier(commands+['datapack list enabled'])
        if 'file/aimc_interrupt' not in enabled:
            raise RuntimeError('First-life counter datapack was not enabled')
        game = await self.open_game(self.directory/'bootstrap-game.jsonl')
        try:
            await game.rpc('connect')
        finally:
            await game.close()
        # Mineflayer disconnect completes before the server necessarily saves
        # the player. A console barrier confirms logout before modifying NBT.
        for _ in range(30):
            try:
                self.require_offline()
                break
            except RuntimeError:
                await asyncio.sleep(.2)
        else:
            raise RuntimeError('Bootstrap player did not log out')

    async def prepare_generated(self, spec, directory):
        validate(spec, self.settings)
        await self.wait_offline()
        # /kill can itself create new loot after selecting existing entities.
        # Disable drops during cleanup and remove any pre-existing items/orbs.
        self.barrier(['gamerule doMobLoot false', 'gamerule naturalRegeneration false',
                      'kill @e[type=!minecraft:player]', 'kill @e[type=minecraft:item]',
                      'kill @e[type=minecraft:experience_orb]', *terrain(spec['environment'])[0]])
        result = subprocess.run(['node', str(ROOT/'scripts/reset_interrupt_player.mjs'),
            str(self.server), self.username], input=json.dumps(spec['initial']),
            check=True, capture_output=True, text=True, timeout=10)
        (directory/'player-reset.json').write_text(result.stdout)
        game = await self.open_game(directory/'game-events.jsonl')
        try:
            await game.rpc('connect')
            initial = await game.observe()
            expected = spec['initial']
            (directory/'initial-state-check.json').write_text(json.dumps(
                dict(expected=expected, actual=initial, model_visible=False), indent=2)+'\n')
            expected_held = next(iter(expected['inventory']), None)
            if (abs(initial['health']-expected['health']) > .01 or initial['food'] != expected['food']
                    or abs(initial['saturation']-expected['saturation']) > .01
                    or initial['xp_level'] != 0 or initial['inventory'] != expected['inventory']
                    or initial['held_item'] != expected_held
                    or expected_held is not None and (initial.get('held') or {}).get('slot') != 36
                    or abs(initial['yaw']-((math.pi-math.radians(expected['yaw']))%(2*math.pi))) > .001
                    or abs(initial['pitch']+math.radians(expected['pitch'])) > .001
                    or any(abs(initial['position'][axis]-expected['position'][axis])>.1 for axis in ('x','y','z'))):
                raise RuntimeError('Live player initial state differs from the scene contract')
            tag = spec['id']
            commands = []
            for entity in spec['entities']:
                p = entity['position']; mob = entity['type']
                hand = 'bow' if mob in ('skeleton','stray') else 'crossbow' if mob=='pillager' else 'iron_axe' if mob=='vindicator' else None
                items = f'[{{id:"minecraft:{hand}",Count:1b}},{{}}]' if hand else '[{},{}]'
                data = f'{{Tags:["{tag}"],NoAI:1b,Invulnerable:1b,PersistenceRequired:1b,IsBaby:0b,CanPickUpLoot:0b,HandItems:{items},ArmorItems:[{{}},{{}},{{}},{{}}]}}'
                commands.append(f'summon minecraft:{mob} {p["x"]} {p["y"]} {p["z"]} {data}')
            self.barrier(commands)
            # This privileged check is private. Neither its counts nor its
            # out-of-observation entities are delivered to a model.
            for _ in range(20):
                found = (await game._post('/get_entities', radius=128))['entities']
                actual = Counter(e['name'] for e in found if e['name'] in MOBS)
                if dict(actual) == spec['spawn_counts']:
                    break
                await asyncio.sleep(.1)
            else:
                raise RuntimeError('Actual live species/counts differ from generated setup')
            expected_positions = Counter((e['type'],e['position']['x'],e['position']['y'],e['position']['z']) for e in spec['entities'])
            actual_positions = Counter((e['name'],*e['pos']) for e in found if e['name'] in MOBS)
            if actual_positions != expected_positions:
                raise RuntimeError('Actual live entity spawn positions differ')
            (directory/'private-setup-verification.json').write_text(json.dumps(
                dict(actual_counts=dict(actual), exact_positions_verified=True, model_visible=False), indent=2)+'\n')
            # Reset only life tracking; cumulative kill totals remain monotonic.
            self.barrier([f'scoreboard players set {self.username} is_live 0',
                f'scoreboard players set {self.username} is_deaths 0',
                *[f'scoreboard players add {self.username} ik_{mob} 0' for mob in MOBS],
                f'execute as {self.username} run function aimc_interrupt:copy'])
            baseline = self.stats()
            cursor = 0
            while True:
                batch = await game._post('/events', since=cursor, limit=500)
                cursor = batch['last_seq']
                if not batch['has_more']:
                    break
            self.barrier(['gamerule doMobLoot true', 'gamerule naturalRegeneration true',
                          f'scoreboard players set {self.username} is_live 1',
                          f'execute as @e[tag={tag}] run data merge entity @s {{NoAI:0b,Invulnerable:0b}}'])
            observation = await game.observe()
            return game, initial, observation, baseline, cursor
        except BaseException:
            await game.close()
            raise

    async def fixture_check(self, spec, directory):
        directory.mkdir()
        game = None
        try:
            game, initial, observation, baseline, cursor = await self.prepare_generated(spec, directory)
            return dict(status='passed', id=spec['id'], environment=spec['environment'],
                        expected_counts=spec['spawn_counts'], initial=initial, game_port=self.game_port,
                        username=self.username, model_loaded=False)
        finally:
            if game:
                await game.close()
            for _ in range(30):
                try:
                    self.require_offline(); break
                except RuntimeError:
                    await asyncio.sleep(.2)
