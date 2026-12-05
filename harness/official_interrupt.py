"""Pure official mc-agent-api v1.3+ adapter for running TickPolicy without /ticks/*."""
from __future__ import annotations

import asyncio
import math
import re
import time
from typing import Any

from .assistance import FOOD
from .hybrid_skills import HUNT_MEAT, MELEE_SWORDS
from .local_map import STONE, character
from .runner import HarnessError, TransportError
from .section_cache import AIR_NAMES, NON_SOLID_LANDING, SectionCache

DIRS = {'东': (1, 0), '西': (-1, 0), '南': (0, 1), '北': (0, -1)}
DIR_KEYS = {'东': 'right', '西': 'left', '南': 'back', '北': 'forward'}
FACES = ((0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1))
HANDOFF = '<交回>'
MELEE_COOLDOWN_CAP = 20
SWORD_PRIORITY = tuple(MELEE_SWORDS)
FOOD_PRIORITY = tuple(FOOD)
ARCHER_MOBS = frozenset(('skeleton', 'stray', 'bogged'))


def _melee_cooldown_ticks(item_name: str | None) -> int:
    if not item_name:
        return 5
    if item_name.endswith('_sword'):
        return 12
    if item_name.endswith('_axe'):
        return 20
    if item_name.endswith('_pickaxe'):
        return 17
    if item_name.endswith('_shovel'):
        return 20
    return 5


def _local_char(name: str | None) -> str:
    if name is None:
        return '?'
    if name == 'occluded':
        return '石'
    return character(name)


def _is_solid(name: str | None) -> bool:
    return name is not None and name not in NON_SOLID_LANDING


def _is_opaque_for_sight(name: str | None) -> bool:
    return name is not None and name not in NON_SOLID_LANDING and not name.endswith(('_leaves', 'glass', 'pane', 'bars', 'fence', 'wall_sign'))


def _building_item(items: list[dict]) -> str | None:
    names = {it['name'] for it in items if it.get('count', 0) > 0}
    if 'dirt' in names:
        return 'dirt'
    for s in sorted(STONE):
        if s in names:
            return s
    for n in sorted(names):
        if n.endswith('_planks'):
            return n
    return None


def _aim_angles(px: float, py: float, pz: float, tx: float, ty: float, tz: float) -> tuple[float, float]:
    dx = tx - px
    dy = (ty + 0.9) - (py + 1.62)
    dz = tz - pz
    yaw = math.atan2(-dx, -dz)
    pitch = math.atan2(dy, max(1e-6, math.hypot(dx, dz)))
    return yaw, pitch


class SlotAssigner:
    """Stable 1..24 entity slot allocator matching scripts/experiments/tick_interrupt/names.mjs."""

    def __init__(self, max_slots: int = 24):
        self.max_slots = max_slots
        self.id_to_slot: dict[int, int] = {}

    def update(self, mobs: list[dict]) -> dict[int, int]:
        live = {m['id'] for m in mobs}
        self.id_to_slot = {eid: slot for eid, slot in self.id_to_slot.items() if eid in live}
        used = set(self.id_to_slot.values())
        slot_to_id: dict[int, int] = {}
        for mob in mobs:
            eid = mob['id']
            slot = self.id_to_slot.get(eid)
            if slot is None:
                for candidate in range(1, self.max_slots + 1):
                    if candidate not in used:
                        slot = candidate
                        break
                if slot is None:
                    slot = self.max_slots
                self.id_to_slot[eid] = slot
                used.add(slot)
            mob['slot'] = slot
            if slot not in slot_to_id:
                slot_to_id[slot] = eid
            mob['slot_owner'] = (slot_to_id[slot] == eid)
        return slot_to_id


class OfficialApiSession:
    """Minimal async HTTP client for official mc-agent-api v1.3+."""

    def __init__(self, base_url: str, token: str | None = None, *, timeout: float = 15.0):
        try:
            from httpx import AsyncClient
        except ModuleNotFoundError:
            from httpx2 import AsyncClient
        self.base_url = base_url.rstrip('/')
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        self.client = AsyncClient(headers=headers, follow_redirects=False, trust_env=False, timeout=timeout)
        self.http_calls = 0

    @classmethod
    async def login(cls, base_url: str, username: str, password: str, *, timeout: float = 15.0) -> 'OfficialApiSession':
        sess = cls(base_url, token=None, timeout=timeout)
        resp = await sess.client.post(f'{sess.base_url}/auth/login', json={'username': username, 'password': password})
        data = resp.json()
        if not data.get('ok') or not data.get('token'):
            await sess.close()
            raise TransportError('login_failed', f'mc-agent-api login failed: {data}')
        sess.client.headers['Authorization'] = f"Bearer {data['token']}"
        return sess

    async def close(self) -> None:
        await self.client.aclose()

    async def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        self.http_calls += 1
        resp = await self.client.request(method, self.base_url + path, json=body)
        payload = resp.json()
        if resp.status_code == 200 and isinstance(payload, dict) and payload.get('ok') is True and 'result' in payload:
            return payload['result']
        err = payload.get('error') if isinstance(payload, dict) else None
        if isinstance(err, dict) and isinstance(err.get('code'), str):
            issue = HarnessError(err['code'], str(err.get('message', 'API error')))
            issue.details = {k: v for k, v in err.items() if k not in ('code', 'message')}
            raise issue
        raise TransportError('game_transport', f'HTTP {resp.status_code}: {payload}')

    async def get(self, path: str) -> dict:
        return await self._request('GET', path)

    async def _post(self, path: str, **body) -> dict:
        return await self._request('POST', path, body)


class OfficialTickInterruptRunner:
    """Runs a frozen TickPolicy over official mc-agent-api v1.3+ endpoints only."""

    def __init__(
        self,
        api: OfficialApiSession,
        policy: Any,
        *,
        objective: str = 'survive',
        requested_ids: list[int] | None = None,
        hunt_meats: list[str] | None = None,
        decision_ms: int = 200,
        window_seconds: float = 30.0,
        allow_handoff: bool = True,
        rng: Any = None,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        record_trajectory: bool = False,
        quiet_exit_seconds: float | None = None,
        poll_cb: Any = None,
    ):
        self.api = api
        self.policy = policy
        self.objective = objective
        self.requested_ids = set(requested_ids or [])
        self.hunt_meats = set(hunt_meats or [])
        self.initial_meat_count: int | None = None
        self.meat_picked = False
        self.decision_ms = decision_ms
        self.window_seconds = window_seconds
        self.allow_handoff = allow_handoff
        self.rng = rng
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.record_trajectory = record_trajectory
        self.quiet_exit_seconds = quiet_exit_seconds
        self.poll_cb = poll_cb
        self.sections = SectionCache(api, ttl=1.5)
        self.slots = SlotAssigner(24)
        self.history = ['<nop>'] * 10
        self.last_attack_at = 0.0
        self.last_held_weapon: str | None = None
        self.keys_held = False
        self.block_targets = self._parse_block_targets(policy.actions)

    @staticmethod
    def _parse_block_targets(actions: list[str]) -> dict[str, tuple[bool, int, int, int, int]]:
        targets = {}
        bit_idx = 0
        for action in actions:
            m = re.match(r'^<([挖放])([东西南北])([+-]\d)>$', action)
            if not m:
                continue
            op, direction, height = m.groups()
            dx, dz = DIRS[direction]
            targets[action] = (op == '挖', dx, int(height), dz, 1 << bit_idx)
            bit_idx += 1
        return targets

    def _clear_sight(self, ax: float, ay: float, az: float, bx: float, by: float, bz: float) -> bool:
        dist = math.dist((ax, ay, az), (bx, by, bz))
        steps = max(1, int(dist * 4))
        for i in range(1, steps):
            t = i / steps
            x = math.floor(ax + (bx - ax) * t)
            y = math.floor(ay + (by - ay) * t)
            z = math.floor(az + (bz - az) * t)
            blk = self.sections._cached_block(x, y, z)
            if _is_opaque_for_sight(blk):
                return False
        return True

    def _can_melee(self, pos: list[float], mob_pos: list[float], health: float | None) -> bool:
        if health is not None and health <= 0:
            return False
        ex, ey, ez = pos[0], pos[1] + 1.62, pos[2]
        mx, my, mz = mob_pos[0], mob_pos[1], mob_pos[2]
        nx = min(max(ex, mx - 0.35), mx + 0.35)
        ny = min(max(ey, my), my + 1.8)
        nz = min(max(ez, mz - 0.35), mz + 0.35)
        if math.dist((ex, ey, ez), (nx, ny, nz)) > 3.0:
            return False
        return self._clear_sight(ex, ey, ez, nx, ny, nz)

    def _compute_block_mask(self, origin: list[int], has_build_item: bool) -> int:
        ox, oy, oz = origin
        bits = 0
        for _, (is_dig, dx, dy, dz, bit) in self.block_targets.items():
            bx, by, bz = ox + dx, oy + dy, oz + dz
            blk = self.sections._cached_block(bx, by, bz)
            if is_dig:
                if _is_solid(blk) and blk != 'bedrock':
                    bits |= bit
            else:
                if has_build_item and blk in AIR_NAMES and not (dx == 0 and dz == 0 and dy in (0, 1)):
                    for fx, fy, fz in FACES:
                        if _is_solid(self.sections._cached_block(bx + fx, by + fy, bz + fz)):
                            bits |= bit
                            break
        return bits

    async def observe(self) -> tuple[dict, dict[int, dict], dict, dict]:
        status, inv, ent_resp = await asyncio.gather(
            self.api.get('/status'),
            self.api.get('/inventory'),
            self.api._post('/get_entities', radius=32),
        )
        pos = status['pos']
        ox, oy, oz = math.floor(pos[0]), math.floor(pos[1]), math.floor(pos[2])
        await self.sections.prefetch_box(ox - 4, oy - 8, oz - 4, ox + 4, oy + 2, oz + 4, max_sections=8)

        layers = []
        for dy in (-1, 0, 1):
            rows = []
            for dz in range(-4, 5):
                rows.append(' '.join(_local_char(self.sections._cached_block(ox + dx, oy + dy, oz + dz)) for dx in range(-4, 5)))
            layers.append({'dy': dy, 'rows': rows})

        drop_rows = []
        for dz in range(-4, 5):
            row = []
            for dx in range(-4, 5):
                val = '?'
                for depth in range(0, 9):
                    blk = self.sections._cached_block(ox + dx, oy - 1 - depth, oz + dz)
                    if blk is None:
                        break
                    if _is_solid(blk):
                        val = '.' if depth == 0 else str(depth)
                        break
                row.append(val)
            drop_rows.append(' '.join(row))

        items = inv.get('items', [])
        held = inv.get('held')
        offhand = inv.get('offhand')
        armor_dict = inv.get('armor') or {}
        armor_list = [(armor_dict.get(k) or {}).get('name') for k in ('head', 'chest', 'legs', 'feet')]
        inv_names = {it['name'] for it in items if it.get('count', 0) > 0}
        if held:
            inv_names.add(held['name'])
        best_sword = next((s for s in SWORD_PRIORITY if s in inv_names), None)
        has_shield = ('shield' in inv_names) or ((offhand or {}).get('name') == 'shield')
        has_bow = ('bow' in inv_names) or ((offhand or {}).get('name') == 'bow')
        arrows = sum(it['count'] for it in items if it['name'] == 'arrow')
        if (offhand or {}).get('name') == 'arrow':
            arrows += offhand.get('count', 0)
        best_food = next((f for f in FOOD_PRIORITY if f in inv_names), None)
        blocking = bool(status.get('blocking'))
        using_item = status.get('using_item')
        eating = bool(using_item and using_item.get('name') in FOOD_PRIORITY)
        food_val = status.get('food', 20)
        health_val = status.get('health', 20)

        raw_entities = ent_resp.get('entities', [])
        mobs = []
        item_drops = []
        for ent in raw_entities:
            etype = ent.get('type')
            epos = ent['pos']
            if etype == 'item' and ent.get('dist', 99) <= 16:
                raw_item = str(ent.get('item') or '')
                iname = raw_item.split('x')[0] if 'x' in raw_item else raw_item
                if iname:
                    item_drops.append({
                        'name': iname,
                        'dx': math.floor(epos[0]) - ox,
                        'dy': math.floor(epos[1]) - oy,
                        'dz': math.floor(epos[2]) - oz,
                        'target_source': None,
                    })
                continue
            is_req = ent['id'] in self.requested_ids
            if etype == 'hostile' or is_req:
                ehealth = ent.get('health')
                if ehealth is not None and ehealth <= 0:
                    continue
                can_m = self._can_melee(pos, epos, ehealth)
                los = self._clear_sight(pos[0], pos[1] + 1.62, pos[2], epos[0], epos[1] + 1.2, epos[2])
                can_s = bool(has_bow and arrows > 0 and los and ent.get('dist', 99) <= 32)
                mob_row = {
                    'id': ent['id'],
                    'type': etype,
                    'name': ent['name'],
                    'pos': epos,
                    'position': {'x': epos[0], 'y': epos[1], 'z': epos[2]},
                    'dist': ent.get('dist', math.dist(pos, epos)),
                    'health': ehealth,
                    'requested': is_req,
                    'can_melee': can_m,
                    'can_shoot': can_s,
                }
                if is_req:
                    mob_row['line_of_sight'] = los
                if ent['name'] == 'creeper':
                    mob_row['primed'] = False  # Unavailable in official mc-agent-api
                if ent['name'] in ARCHER_MOBS:
                    mob_row['archery'] = {'bow': True, 'line_of_sight': los, 'drawing': False}
                mobs.append(mob_row)

        mobs.sort(key=lambda m: (m['dist'], m['id']))
        slot_to_id = self.slots.update(mobs)
        slot_to_mob = {m['slot']: m for m in mobs if m.get('slot_owner')}

        now = time.monotonic()
        held_name = (held or {}).get('name')
        if self.last_held_weapon is not None and held_name != self.last_held_weapon:
            self.last_attack_at = now
        self.last_held_weapon = held_name
        cooldown = _melee_cooldown_ticks(best_sword or held_name)
        elapsed_ticks = min(MELEE_COOLDOWN_CAP, int((now - self.last_attack_at) * 20))

        hostile_near = any(m['type'] == 'hostile' and m['dist'] <= 12.0 for m in mobs)
        handoff_locked = (not self.allow_handoff) or hostile_near or bool(self.requested_ids & {m['id'] for m in mobs})

        if self.hunt_meats:
            cur_meat = sum(it['count'] for it in items if it['name'] in self.hunt_meats)
            if self.initial_meat_count is None:
                self.initial_meat_count = cur_meat
            elif cur_meat > self.initial_meat_count:
                self.meat_picked = True
        food_drops = [d for d in item_drops if d['name'] in self.hunt_meats] if self.objective == 'hunt_animal' else []

        sf_block = {
            'objective': self.objective,
            'armor': armor_list,
            'item_drops': item_drops,
            'target_picked': None,
        }
        if self.objective == 'hunt_animal':
            sf_block['food_drops'] = food_drops
            sf_block['meat_picked'] = self.meat_picked

        obs = {
            'hazard_observation_schema': 'hazard_depth_v1',
            'combat_observation_schema': 'hostile_health_v1',
            'drop_map': {'radius': 4, 'rows': drop_rows},
            'environment_state': {
                'on_fire': bool(status.get('on_fire')),
                'oxygen': status.get('oxygen', 20),
                'in_water': bool(status.get('in_water')),
                'in_lava': bool(status.get('in_lava')),
            },
            'position': {'x': pos[0], 'y': pos[1], 'z': pos[2]},
            'local_map': {'radius': 4, 'origin': [ox, oy, oz], 'layers': layers},
            'nearby_entities': mobs,
            'requested_remaining': len(self.requested_ids & {m['id'] for m in mobs}),
            'handoff_locked': handoff_locked,
            'block_mask': self._compute_block_mask([ox, oy, oz], _building_item(items) is not None),
            'survival_food': sf_block,
            'equipment': {
                'best_sword': best_sword,
                'has_shield': has_shield,
                'has_bow': has_bow,
                'arrows': arrows,
            },
            'melee_state': {
                'ticks_since_attack': elapsed_ticks,
                'cooldown_ticks': cooldown,
                'ready': elapsed_ticks >= cooldown,
            },
            'shield_state': {
                'equipped': (offhand or {}).get('name') == 'shield',
                'raised': blocking,
                'cooldown': 0,
                'equipping': False,
                'can_raise': (not blocking) and has_shield,
                'using_offhand': blocking,
            },
            'food_state': {
                'health': health_val,
                'hunger': food_val,
                'available': best_food,
                'eating': eating,
                'can_eat': bool(best_food and food_val < 20 and not eating),
            },
            'bow_state': {
                'equipped': (held_name == 'bow'),
                'available': has_bow,
                'arrows': arrows,
                'drawing': False,
                'target_slot': None,
                'draw_ticks': 0,
            },
        }
        return obs, slot_to_mob, status, inv

    async def dispatch(self, action: str, obs: dict, slot_to_mob: dict[int, dict], status: dict, inv: dict) -> str:
        if action == HANDOFF:
            if self.keys_held:
                await self._safe_post('/control', wait=False)
                self.keys_held = False
            return 'handoff'
        if action == '<nop>':
            if self.keys_held:
                await self._safe_post('/control', wait=False)
                self.keys_held = False
            return 'nop'
        if action.startswith('<向'):
            d = action[2]
            dx, dz = DIRS[d]
            in_water = bool(status.get('in_water'))
            blocking = bool(status.get('blocking'))
            ctrl: dict[str, Any] = {'ms': max(260, self.decision_ms + 80), 'wait': False}
            if in_water:
                ctrl['jump'] = True
            if blocking:
                yaw = float(status.get('yaw', 0.0))
                fwd = -dx * math.sin(yaw) - dz * math.cos(yaw)
                rgt = dx * math.cos(yaw) - dz * math.sin(yaw)
                thresh = math.sin(math.pi / 8)
                if abs(fwd) >= thresh:
                    ctrl['forward' if fwd > 0 else 'back'] = True
                if abs(rgt) >= thresh:
                    ctrl['right' if rgt > 0 else 'left'] = True
                if not any(k in ctrl for k in ('forward', 'back', 'left', 'right')):
                    ctrl['forward'] = True
            else:
                ctrl['yaw'] = 0.0
                ctrl[DIR_KEYS[d]] = True
            ok = await self._safe_post('/control', **ctrl)
            self.keys_held = ok
            return 'move' if ok else 'move_failed'
        if action.startswith('<攻击'):
            slot = int(action[3:-1])
            mob = slot_to_mob.get(slot)
            if not mob:
                return 'target_missing'
            best_sword = obs['equipment'].get('best_sword')
            held_name = (inv.get('held') or {}).get('name')
            if best_sword and held_name != best_sword:
                await self._safe_post('/equip', item=best_sword, slot='hand')
            if status.get('blocking'):
                await self._safe_post('/posture', shield=False)
            yaw, pitch = _aim_angles(*status['pos'], *mob['pos'])
            ok = await self._safe_post('/control', hit=True, yaw=yaw, pitch=pitch, ms=60, wait=False, stop_on=[])
            self.keys_held = False
            if ok:
                self.last_attack_at = time.monotonic()
                return 'attack_sent'
            return 'attack_failed'
        if action == '<举盾>':
            hostiles = [m for m in obs['nearby_entities'] if m['type'] == 'hostile']
            if hostiles:
                await self._safe_post('/look', entity_id=hostiles[0]['id'])
            ok = await self._safe_post('/posture', shield=True)
            return 'shield_raised' if ok else 'shield_failed'
        if action == '<收盾>':
            ok = await self._safe_post('/posture')
            return 'shield_lowered' if ok else 'shield_lower_failed'
        if action == '<吃>':
            food_item = obs['food_state'].get('available')
            if not food_item:
                return 'eat_unavailable'
            if self.keys_held:
                await self._safe_post('/control', wait=False)
                self.keys_held = False
            ok = await self._safe_post('/use_item', item=food_item, stop_on=[])
            return 'ate' if ok else 'eat_failed'
        if action.startswith('<射'):
            slot = int(action[2:-1])
            mob = slot_to_mob.get(slot)
            if not mob:
                return 'bow_unavailable'
            if self.keys_held:
                await self._safe_post('/control', wait=False)
                self.keys_held = False
            ok = await self._safe_post('/shoot', entity_id=mob['id'], weapon='bow', charge_ms=1100, stop_on=[])
            return 'shot_fired' if ok else 'shot_failed'
        if action in self.block_targets:
            is_dig, dx, dy, dz, _ = self.block_targets[action]
            ox, oy, oz = obs['local_map']['origin']
            tx, ty, tz = ox + dx, oy + dy, oz + dz
            if self.keys_held:
                await self._safe_post('/control', wait=False)
                self.keys_held = False
            if is_dig:
                ok = await self._safe_post('/dig', pos=[tx, ty, tz], collect=False, timeout=1500, stop_on=[])
                self.sections.invalidate(tx, ty, tz)
                return 'dug' if ok else 'dig_failed'
            bitem = _building_item(inv.get('items', []))
            if not bitem:
                return 'no_block_item'
            ok = await self._safe_post('/place', item=bitem, pos=[tx, ty, tz], timeout=1500, stop_on=[])
            self.sections.invalidate(tx, ty, tz)
            return 'placed' if ok else 'place_failed'
        return 'ignored'

    async def _safe_post(self, path: str, **body) -> bool:
        try:
            await self.api._post(path, **body)
            return True
        except HarnessError:
            return False
        except Exception:
            if path != '/stop':
                try:
                    await self.api._post('/stop')
                except Exception:
                    pass
            return False

    async def run_episode(self) -> dict:
        started = time.monotonic()
        last_threat_at = started
        step_latencies_ms: list[float] = []
        action_counts: dict[str, int] = {}
        dispatch_counts: dict[str, int] = {}
        steps = 0
        dead = False
        handoff = False
        last_health = 20.0
        min_health = 20.0
        initial_health = None
        initial_death = None
        seen_hostiles: set[int] = set()
        last_live_hostiles: set[int] = set()
        prev_health: float | None = None
        prev_hostile_hp: dict[int, float] = {}
        trajectory: list[dict] = []

        def _apply_step_reward(cur_hp: float, cur_mobs: list[dict], is_dead: bool) -> None:
            nonlocal prev_health, prev_hostile_hp
            if not trajectory:
                prev_health = cur_hp
                prev_hostile_hp = {m['id']: float(m.get('health') or 20.0) for m in cur_mobs if m['type'] == 'hostile'}
                return
            r = 0.0
            if prev_health is not None and cur_hp < prev_health:
                r -= 0.05 * (prev_health - cur_hp)
            if is_dead:
                r -= 1.0
            cur_hp_map = {m['id']: float(m.get('health') or 20.0) for m in cur_mobs if m['type'] == 'hostile'}
            for eid, old_hp in prev_hostile_hp.items():
                if eid in cur_hp_map:
                    if cur_hp_map[eid] < old_hp:
                        r += 0.05 * (old_hp - cur_hp_map[eid])
                else:
                    # Mob disappeared (killed or despawned)
                    r += 1.0
            trajectory[-1]['reward'] += r
            prev_health = cur_hp
            prev_hostile_hp = cur_hp_map

        try:
            while time.monotonic() - started < self.window_seconds:
                t0 = time.monotonic()
                obs, slot_to_mob, status, inv = await self.observe()
                cur_death = status.get('last_death')
                if initial_death is None and steps == 0:
                    initial_death = cur_death
                if (status.get('alive') is False or status.get('health', 0) <= 0
                        or (cur_death is not None and cur_death != initial_death)):
                    dead = True
                    last_health = 0.0
                    min_health = 0.0
                    if self.record_trajectory:
                        _apply_step_reward(0.0, obs['nearby_entities'], True)
                    break
                last_health = float(status.get('health', 20.0))
                if initial_health is None:
                    initial_health = last_health
                min_health = min(min_health, last_health)
                cur_hostiles = {m['id'] for m in obs['nearby_entities'] if m['type'] == 'hostile'}
                seen_hostiles |= cur_hostiles
                last_live_hostiles = cur_hostiles
                if self.record_trajectory:
                    _apply_step_reward(last_health, obs['nearby_entities'], False)

                if self.poll_cb is not None and (steps % 4 == 0):
                    try:
                        await self.poll_cb()
                    except Exception:
                        pass
                if self.quiet_exit_seconds is not None and steps >= 15:
                    nearest_h_dist = min((float(m.get('dist', 99.0)) for m in obs['nearby_entities'] if m['type'] == 'hostile'), default=99.0)
                    if nearest_h_dist <= 14.0 or (prev_health is not None and last_health < prev_health):
                        last_threat_at = time.monotonic()
                    elif (time.monotonic() - last_threat_at) >= self.quiet_exit_seconds:
                        handoff = True
                        break
                if prev_health is None or last_health < prev_health:
                    last_threat_at = time.monotonic()
                prev_health_live = last_health
                if hasattr(self.policy, 'decide_remote'):
                    action = await self.policy.decide_remote(obs, self.history, steps)
                    choice = {'a': 0, 'lp': 0.0, 'v': 0.0}
                    ids, slots = [], 0
                else:
                    ids, slots = self.policy.encode(obs, self.history)
                    choice = self.policy.decide(
                        ids, slots, rng=self.rng,
                        temperature=self.temperature, top_k=self.top_k, top_p=self.top_p,
                    )
                    action = self.policy.actions[choice['a']]
                outcome = await self.dispatch(action, obs, slot_to_mob, status, inv)
                dt_ms = (time.monotonic() - t0) * 1000.0
                step_latencies_ms.append(dt_ms)
                steps += 1
                self.history = [*self.history[1:], action]
                action_counts[action] = action_counts.get(action, 0) + 1
                dispatch_counts[outcome] = dispatch_counts.get(outcome, 0) + 1
                if self.record_trajectory:
                    step_r = 0.0
                    if outcome == 'attack_sent':
                        step_r += 0.02
                    elif outcome in ('move_failed', 'attack_failed', 'dig_failed', 'shot_failed'):
                        step_r -= 0.02
                    trajectory.append({
                        'ids': ids,
                        'slots': slots,
                        'a': choice['a'],
                        'lp': choice['lp'],
                        'v': choice['v'],
                        'reward': step_r,
                        'forced': False,
                    })
                if outcome == 'handoff':
                    handoff = True
                    break
                sleep_s = (self.decision_ms / 1000.0) - (time.monotonic() - t0)
                if sleep_s > 0.005:
                    await asyncio.sleep(sleep_s)
        finally:
            await self._safe_post('/control', wait=False)
            await self._safe_post('/posture')
            await self._safe_post('/stop')

        if self.record_trajectory and trajectory:
            if not dead:
                trajectory[-1]['reward'] += 1.0
                if self.objective == 'kill_hostile':
                    rem_req = len(self.requested_ids & last_live_hostiles)
                    if rem_req == 0:
                        trajectory[-1]['reward'] += 0.5
                    else:
                        trajectory[-1]['reward'] -= 0.5 * rem_req
                elif self.objective == 'hunt_animal':
                    if self.meat_picked:
                        trajectory[-1]['reward'] += 1.0
                elif handoff:
                    trajectory[-1]['reward'] += 0.3

        sorted_lat = sorted(step_latencies_ms)
        p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else None
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else None
        out = {
            'survived': not dead,
            'dead': dead,
            'handoff': handoff,
            'steps': steps,
            'elapsed_s': round(time.monotonic() - started, 2),
            'initial_health': initial_health,
            'final_health': last_health,
            'min_health': min_health,
            'seen_hostiles': len(seen_hostiles),
            'remaining_hostiles': len(last_live_hostiles),
            'http_calls': self.api.http_calls,
            'latency_ms': {
                'p50': round(p50, 1) if p50 is not None else None,
                'p95': round(p95, 1) if p95 is not None else None,
                'mean': round(sum(step_latencies_ms) / len(step_latencies_ms), 1) if step_latencies_ms else None,
            },
            'actions': action_counts,
            'dispatch': dispatch_counts,
        }
        if self.record_trajectory:
            out['trajectory'] = trajectory
            out['total_reward'] = round(sum(s['reward'] for s in trajectory), 3)
        return out


class GameClientApiAdapter:
    """Wraps harness.game.GameClient so OfficialTickInterruptRunner shares its HTTP pool & token."""

    def __init__(self, game):
        self.game = game
        self.http_calls = 0

    async def get(self, path: str) -> dict:
        self.http_calls += 1
        return await self.game._request('GET', path)

    async def _post(self, path: str, **body) -> dict:
        self.http_calls += 1
        return await self.game._post(path, **body)


class RemoteTickPolicy:
    """Zero-torch asyncio TCP client for scripts/experiments/tick_interrupt/serve.py (dual-checkpoint PPO)."""

    def __init__(self, host: str = '127.0.0.1', port: int = 19612, *, timeout: float = 4.0):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.reader = None
        self.writer = None
        self.actions: list[str] = []
        self.handshake: dict = {}

    async def connect(self) -> None:
        import json
        self.reader, self.writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port), timeout=self.timeout
        )
        self.writer.write((json.dumps({'registry': []}) + '\n').encode('utf-8'))
        await asyncio.wait_for(self.writer.drain(), timeout=self.timeout)
        line = await asyncio.wait_for(self.reader.readline(), timeout=self.timeout)
        if not line:
            raise TransportError('official_interrupt_closed', 'Remote tick policy server closed on handshake')
        self.handshake = json.loads(line.decode('utf-8'))
        self.actions = list(self.handshake.get('actions') or [])

    async def decide_remote(self, observation: dict, history: list[str], tick: int) -> str:
        import json
        if self.writer is None or self.reader is None:
            raise TransportError('official_interrupt_closed', 'Remote tick policy not connected')
        payload = {'tick': int(tick), 'observation': observation, 'history': list(history)}
        self.writer.write((json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8'))
        await asyncio.wait_for(self.writer.drain(), timeout=self.timeout)
        line = await asyncio.wait_for(self.reader.readline(), timeout=self.timeout)
        if not line:
            raise TransportError('official_interrupt_closed', 'Remote tick policy server closed mid-episode')
        reply = json.loads(line.decode('utf-8'))
        return str(reply.get('action') or '<nop>')

    async def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
                await self.writer.wait_closed()
            except Exception:
                pass
            self.writer = None
            self.reader = None


def parse_interrupt_endpoint(endpoint: str) -> tuple[str, int]:
    ep = str(endpoint or '').strip()
    if '://' in ep:
        ep = ep.split('://', 1)[1]
    ep = ep.split('/', 1)[0]
    if ':' in ep:
        host, port_s = ep.rsplit(':', 1)
        return host or '127.0.0.1', int(port_s)
    return ep or '127.0.0.1', 19612


async def run_official_interrupt(
    game,
    manager,
    world: str,
    log,
    *,
    endpoint: str = '127.0.0.1:19612',
    decision_ms: int = 200,
    window_seconds: float = 30.0,
    quiet_exit_seconds: float = 6.0,
    fallback_executor=None,
    policy_factory=None,
):
    """Drop-in replacement for run_native_interrupt using pure official mc-agent-api v1.3+ endpoints."""
    import json
    from .runner import Mode

    identity = manager.active_context()
    source = Mode(identity['source'])
    host, port = parse_interrupt_endpoint(endpoint)
    policy = policy_factory(host, port) if policy_factory is not None else RemoteTickPolicy(host, port)
    try:
        if hasattr(policy, 'connect'):
            await policy.connect()
        api = GameClientApiAdapter(game)
        runner = OfficialTickInterruptRunner(
            api,
            policy,
            objective='survive',
            requested_ids=identity.get('kill_entity_ids') or [],
            decision_ms=decision_ms,
            window_seconds=window_seconds,
            allow_handoff=True,
            quiet_exit_seconds=quiet_exit_seconds,
            poll_cb=manager.poll,
        )
        summary = await runner.run_episode()
    except Exception as exc:
        log('official_interrupt_fallback', {'interrupt_id': identity['id'], 'error': repr(exc), 'endpoint': endpoint})
        # Guaranteed safe cleanup & fallback escape so the match NEVER crashes on policy server hiccup!
        for path, body in (('/control', {'wait': False}), ('/posture', {}), ('/stop', {})):
            try:
                await game._post(path, **body)
            except Exception:
                pass
        if fallback_executor is not None:
            try:
                await fallback_executor(
                    {'id': f"oi_fb_{identity['id']}", 'function': {'name': 'skill_escape_and_heal'}},
                    {'min_safe_distance': 16},
                )
            except Exception:
                pass
        obs_fb = await game.observe()
        if obs_fb.get('alive') is False or float(obs_fb.get('health', 1) or 0) <= 0:
            manager.grant_replan_grace(12.0, breakable=True)
            return Mode.THINKING, json.dumps({
                'kind': 'interrupt_return', 'source': source.value,
                'reason': 'interrupt_death', 'report': {'fallback_error': repr(exc)},
            })
        return manager.exit(source, json.dumps({'fallback_error': repr(exc)}), obs_fb, native_reason='official_interrupt_fallback')
    finally:
        if hasattr(policy, 'close'):
            await policy.close()

    log('official_interrupt_ticks', {**summary, 'interrupt_id': identity['id'], 'endpoint': endpoint})
    if summary.get('dead'):
        manager.consecutive_interrupt_deaths = getattr(manager, 'consecutive_interrupt_deaths', 0) + 1
        manager.grant_replan_grace(12.0, breakable=True)
        return Mode.THINKING, json.dumps({
            'kind': 'interrupt_return', 'source': source.value,
            'reason': 'interrupt_death', 'report': summary,
        })

    manager.consecutive_interrupt_deaths = 0
    observation = await game.observe()
    if (
        observation.get('alive') is False
        or float(observation.get('health', 1) or 0) <= 0
        or observation.get('last_death') != (manager.frame.get('entry_observation') or {}).get('last_death')
    ):
        manager.grant_replan_grace(12.0, breakable=True)
        return Mode.THINKING, json.dumps({
            'kind': 'interrupt_return', 'source': source.value,
            'reason': 'interrupt_death', 'report': summary,
        })
    reason = 'policy_handoff' if summary.get('handoff') else 'quiet_timeout_fallback'
    return manager.exit(source, json.dumps(summary), observation, native_reason=reason)
