"""Model wrappers from the AMD distilled hybrid harness."""
import asyncio
import json
from .hybrid_skills import (EDIBLE_FOODS, MELEE_WEAPONS, _best_item, _dist3d, _has_any,
                            _iter_entities, _repulsion_direction)


def _latest_observation(messages):
    for message in reversed(messages or []):
        if message.get('role') != 'user' or not isinstance(message.get('content'), str):
            continue
        try:
            parsed = json.loads(message['content'])
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and parsed.get('kind') == 'observation' and isinstance(parsed.get('state'), dict):
            return parsed['state']
    return None


def _entry_source_and_death(messages):
    for message in reversed(messages or []):
        if message.get('role') != 'user' or not isinstance(message.get('content'), str):
            continue
        try:
            parsed = json.loads(message['content'])
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        kind = parsed.get('kind')
        if kind == 'interrupt_entry':
            entry_obs = parsed.get('entry_observation') if isinstance(parsed.get('entry_observation'), dict) else {}
            return parsed.get('source') or parsed.get('from'), entry_obs.get('last_death')
        if kind == 'mode_entry':
            raw_payload = parsed.get('payload')
            inner = raw_payload if isinstance(raw_payload, dict) else None
            if isinstance(raw_payload, str):
                try:
                    decoded = json.loads(raw_payload)
                    inner = decoded if isinstance(decoded, dict) else None
                except (TypeError, ValueError):
                    inner = None
            source = (inner or {}).get('source') or parsed.get('from')
            entry_obs = (inner or {}).get('entry_observation') if isinstance((inner or {}).get('entry_observation'), dict) else parsed.get('entry_observation')
            entry_obs = entry_obs if isinstance(entry_obs, dict) else {}
            return source, entry_obs.get('last_death')
    return None, None


RANGED_OR_DANGEROUS_HOSTILES = frozenset({
    'creeper', 'skeleton', 'stray', 'bogged', 'pillager', 'witch',
    'blaze', 'ghast', 'phantom', 'wither_skeleton', 'warden',
    'ravager', 'evoker', 'vindicator', 'piglin_brute', 'breeze',
})


def _entry_interrupt_id(messages):
    for msg in reversed(messages or []):
        if msg.get('role') != 'user':
            continue
        try:
            parsed = json.loads(msg.get('content') or '')
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, dict):
            continue
        if parsed.get('kind') == 'mode_entry':
            payload = parsed.get('payload')
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    payload = None
            if isinstance(payload, dict) and payload.get('kind') == 'interrupt_entry':
                return payload.get('id')
        elif parsed.get('kind') == 'interrupt_entry':
            return parsed.get('id')
    return None


class HybridInterruptModel:
    """Layer-0 deterministic combat and survival reflex wrapper around Mode.INTERRUPT."""

    def __init__(self, inner, *, max_reflex_turns=8, max_reflex_errors=3, quiet_sleep_seconds=2.15):
        self.model = inner
        self.max_reflex_turns = max_reflex_turns
        self.max_reflex_errors = max_reflex_errors
        self.quiet_sleep_seconds = quiet_sleep_seconds
        self._seq = 0
        self._active_interrupt_id = None
        self._frame_reflex_turns = 0
        self._frame_errors = 0
        self._frame_not_quiet = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _recent_session_stats(self, messages):
        """Count reflex turns, non-quiet errors, and interrupt_not_quiet retries.

        Note: Session history pins the current `mode_entry` right before the trailing
        `observation`, AFTER prior turn assistant/tool messages. Breaking on the first
        `mode_entry` seen in reverse order skipped ALL prior tool results! Scan across
        the message list skipping pinned entry envelopes, and reset per interrupt_id.
        """
        int_id = _entry_interrupt_id(messages)
        if int_id is not None and int_id != self._active_interrupt_id:
            self._active_interrupt_id = int_id
            self._frame_reflex_turns = 0
            self._frame_errors = 0
            self._frame_not_quiet = 0

        reflex_turns = 0
        errors = 0
        not_quiet = 0
        seen_history_turn = False
        for msg in reversed(messages or []):
            role = msg.get('role')
            if role == 'user':
                try:
                    parsed = json.loads(msg.get('content') or '')
                except (TypeError, ValueError):
                    parsed = None
                if isinstance(parsed, dict) and parsed.get('kind') in ('mode_entry', 'interrupt_entry'):
                    # Only break on an OLDER mode_entry before we already scanned history turns.
                    if seen_history_turn:
                        break
                    continue
            elif role == 'assistant':
                seen_history_turn = True
                for call in msg.get('tool_calls') or []:
                    if str(call.get('id', '')).startswith('reflex_'):
                        reflex_turns += 1
            elif role == 'tool':
                seen_history_turn = True
                try:
                    res = json.loads(msg.get('content') or '')
                except (TypeError, ValueError):
                    res = None
                if isinstance(res, dict) and res.get('status') == 'failed':
                    err_obj = res.get('error') if isinstance(res.get('error'), dict) else {}
                    if err_obj.get('code') == 'interrupt_not_quiet':
                        not_quiet += 1
                    else:
                        errors += 1
        if int_id is not None:
            self._frame_errors = max(self._frame_errors, errors)
            self._frame_not_quiet = max(self._frame_not_quiet, not_quiet)
            return (
                max(reflex_turns, self._frame_reflex_turns),
                self._frame_errors,
                self._frame_not_quiet,
            )
        return reflex_turns, errors, not_quiet

    def _build_reply(self, tool_name, arguments, rule_name):
        self._seq += 1
        self._frame_reflex_turns += 1
        return {
            'message': {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': f'reflex_{self._seq}',
                    'type': 'function',
                    'function': {
                        'name': tool_name,
                        'arguments': json.dumps(arguments, ensure_ascii=False, separators=(',', ':')),
                    },
                }],
            },
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
            'provider': 'hybrid_reflex',
            'reflex': rule_name,
        }

    async def complete(self, messages, tools):
        allowed = {tool['name'] for tool in tools}
        obs = _latest_observation(messages)
        if not isinstance(obs, dict) or not isinstance(obs.get('position'), dict):
            return await self.model.complete(messages, tools)

        reflex_turns, errors, not_quiet = self._recent_session_stats(messages)
        if reflex_turns >= self.max_reflex_turns or errors >= self.max_reflex_errors:
            return await self.model.complete(messages, tools)

        health = float(obs.get('health', 20))
        food = float(obs.get('food', 20))
        pos = obs['position']
        inv = obs.get('inventory') if isinstance(obs.get('inventory'), dict) else {}
        held = obs.get('held_item')
        hostiles = sorted(
            [e for e in _iter_entities(obs.get('nearby_entities'))
             if e.get('type') == 'hostile' and e.get('id') is not None],
            key=lambda e: _dist3d(pos, e.get('position') or e.get('pos')),
        )
        nearest_dist = _dist3d(pos, hostiles[0].get('position') or hostiles[0].get('pos')) if hostiles else float('inf')
        close_hostiles_10 = [e for e in hostiles if _dist3d(pos, e.get('position') or e.get('pos')) <= 10.0]
        close_hostiles_14 = [e for e in hostiles if _dist3d(pos, e.get('position') or e.get('pos')) <= 14.0]
        ranged_hostiles_16 = [
            e for e in hostiles
            if str(e.get('name', '')).lower() in RANGED_OR_DANGEROUS_HOSTILES
            and _dist3d(pos, e.get('position') or e.get('pos')) <= 16.0
        ]
        weapon = _has_any(inv, held, MELEE_WEAPONS)
        edible = _best_item(inv, EDIBLE_FOODS)

        source, entry_death = _entry_source_and_death(messages)
        died = obs.get('last_death') is not None and obs.get('last_death') != entry_death

        # Fast clean return right after respawn if no immediate threat at spawn.
        if died and not close_hostiles_10 and 'switch_mode' in allowed:
            if not_quiet >= 1:
                await asyncio.sleep(self.quiet_sleep_seconds)
            return self._build_reply('switch_mode', {'mode': 'thinking', 'payload': None}, 'l0_post_death_return')

        if health < 14 and food < 20 and edible and nearest_dist > 5.0 and 'use_item' in allowed:
            return self._build_reply('use_item', {'item': edible}, 'l0_eat_food')

        if hostiles and hostiles[0].get('name') == 'creeper' and nearest_dist <= 6.5:
            if 'skill_escape_and_heal' in allowed:
                return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 16}, 'l0_evade_creeper')
            if 'navigate' in allowed:
                ux, uz = _repulsion_direction(pos, hostiles)
                return self._build_reply('navigate', {'position': {'x': int(round(pos['x'] + ux * 16)), 'z': int(round(pos['z'] + uz * 16))}, 'stop_on': ['death']}, 'l0_evade_creeper')

        # Never melee ranged/explosive/heavy mobs over HTTP API: retreat + break LoS / shield.
        if ranged_hostiles_16:
            if 'skill_escape_and_heal' in allowed:
                return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 16}, 'l0_evade_ranged')
            if 'navigate' in allowed:
                ux, uz = _repulsion_direction(pos, ranged_hostiles_16)
                return self._build_reply('navigate', {'position': {'x': int(round(pos['x'] + ux * 16)), 'z': int(round(pos['z'] + uz * 16))}, 'stop_on': ['death']}, 'l0_evade_ranged')

        if close_hostiles_10 and (health <= 10 or len(close_hostiles_10) >= 2 or weapon is None):
            if 'skill_escape_and_heal' in allowed:
                return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 14}, 'l0_tactical_retreat')
            if 'navigate' in allowed:
                ux, uz = _repulsion_direction(pos, close_hostiles_10)
                return self._build_reply('navigate', {'position': {'x': int(round(pos['x'] + ux * 14)), 'z': int(round(pos['z'] + uz * 14))}, 'stop_on': ['death']}, 'l0_tactical_retreat')

        # Only 1v1 melee soft melee mobs at close range with weapon + healthy HP + bounded 6s timeout.
        if (weapon is not None and health >= 12 and len(close_hostiles_10) == 1
                and str(hostiles[0].get('name', '')).lower() not in RANGED_OR_DANGEROUS_HOSTILES
                and nearest_dist <= 6.0 and 'attack_entity' in allowed):
            return self._build_reply('attack_entity', {'entity_id': int(hostiles[0]['id']), 'timeout': 6000}, 'l0_melee_1v1')

        # If a hostile is still between 6m and 14m, disengage instead of falling through to untrained 9B.
        if close_hostiles_14 and 'skill_escape_and_heal' in allowed:
            return self._build_reply('skill_escape_and_heal', {'min_safe_distance': 16}, 'l0_disengage_midrange')

        if not close_hostiles_14 and (health >= 12 or not edible or food >= 20) and 'switch_mode' in allowed:
            if not_quiet >= 1:
                await asyncio.sleep(self.quiet_sleep_seconds)
            target_mode = 'task' if source == 'task' and not died else 'thinking'
            return self._build_reply('switch_mode', {'mode': target_mode, 'payload': None}, 'l0_clear_return')

        return await self.model.complete(messages, tools)


class HybridTaskModel:
    """Prevents Mode.TASK from ending the entire overnight run on an empty-tool-call reply."""

    def __init__(self, inner):
        self.model = inner
        self._seq = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def complete(self, messages, tools):
        reply = await self.model.complete(messages, tools)
        msg = reply.get('message') if isinstance(reply, dict) else None
        calls = (msg or {}).get('tool_calls') or []
        allowed = {tool['name'] for tool in tools}
        if not calls and 'switch_mode' in allowed:
            self._seq += 1
            patched = dict(reply)
            patched['message'] = {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': f'hybrid_task_switch_{self._seq}',
                    'type': 'function',
                    'function': {
                        'name': 'switch_mode',
                        'arguments': json.dumps({'mode': 'thinking', 'payload': None}, separators=(',', ':')),
                    },
                }],
            }
            patched['hybrid_task_handoff'] = True
            return patched
        return reply
