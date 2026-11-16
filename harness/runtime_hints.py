"""Progressive survival knowledge. Recommendations are guidance, never rewards or facts."""
import copy
import hashlib
import json
from pathlib import Path

VERSION = 'runtime-survival-hints-v1'
LIBRARY_PATH = Path(__file__).resolve().parents[1] / 'configs/harness/runtime-hints.json'
LIBRARY = json.loads(LIBRARY_PATH.read_text())
ENTRIES = {entry['id']: entry for entry in LIBRARY['entries']}
LIBRARY_SHA256 = hashlib.sha256(LIBRARY_PATH.read_bytes()).hexdigest()
CONTEXT_CHARS = 4800
PICKS = {'wooden_pickaxe': 1, 'golden_pickaxe': 1, 'stone_pickaxe': 2, 'copper_pickaxe': 2,
         'iron_pickaxe': 3, 'diamond_pickaxe': 4, 'netherite_pickaxe': 5}


def settings(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict) or not set(value) <= {'enabled', 'max_candidates', 'stagnation_decisions'}:
        raise ValueError('Invalid runtime_hints settings')
    result = dict(enabled=True, max_candidates=3, stagnation_decisions=6)
    result.update(value)
    if type(result['enabled']) is not bool:
        raise ValueError('runtime_hints.enabled must be boolean')
    for key, low, high in (('max_candidates', 1, 3), ('stagnation_decisions', 3, 64)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('Invalid runtime_hints.' + key)
    return result


def validate_ids(value):
    if value is None:
        return []
    if (not isinstance(value, list) or len(value) > 3 or
            any(not isinstance(item, str) or item not in ENTRIES for item in value) or
            len(set(value)) != len(value)):
        raise ValueError('hint_ids must be up to 3 distinct runtime hint IDs from the directory')
    return value


def contract(value=None):
    return dict(version=VERSION, library_version=LIBRARY['version'], library_sha256=LIBRARY_SHA256,
                minecraft_version=LIBRARY['minecraft_version'], config=settings(value))


def _name(value):
    return value.removeprefix('minecraft:') if isinstance(value, str) else ''


def facts(observation, progress=None):
    """None stays unknown. Physical slots supply durability; milestones never supply tools."""
    state = observation if isinstance(observation, dict) else {}
    raw = state.get('inventory')
    inventory = ({_name(k): v for k, v in raw.items()} if isinstance(raw, dict) and
                 all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in raw.items()) else None)
    slots = list(state.get('inventory_items') or [])
    equipment = state.get('equipment')
    if isinstance(equipment, dict): slots.extend(equipment.values())
    slots.extend(state.get(k) for k in ('held_item', 'offhand_item'))
    tools = []
    for item in slots:
        if not isinstance(item, dict) or _name(item.get('name')) not in PICKS:
            continue
        remaining = item.get('durability')
        remaining = (remaining[0] if isinstance(remaining, (list, tuple)) and len(remaining) == 2 and
                     type(remaining[0]) is int and type(remaining[1]) is int and
                     0 <= remaining[0] <= remaining[1] and remaining[1] > 0 else None)
        tool = dict(name=_name(item['name']), remaining=remaining)
        if tool not in tools: tools.append(tool)
    # Inventory counts establish possession, not unknown durability.
    if inventory is not None:
        tools.extend(dict(name=name, remaining=None) for name in PICKS if inventory.get(name, 0) > 0
                     and not any(t['name'] == name for t in tools))
    usable = max((PICKS[t['name']] for t in tools if t['remaining'] is not None and t['remaining'] > 0), default=0)
    possible = max((PICKS[t['name']] for t in tools if t['remaining'] is None), default=0)
    actual = (progress or {}).get('actual_progress') or {}
    nearby = state.get('nearby_blocks')
    names = nearby.get('names') if isinstance(nearby, dict) else None
    return dict(inventory=inventory, tools=tools, pick_tier=usable,
                possible_pick_tier=possible,
                pick_available=True if usable else None if possible or inventory is None else False,
                health=state.get('health'), food=state.get('food'), dimension=state.get('dimension'),
                time_of_day=state.get('time_of_day'), equipment=copy.deepcopy(equipment),
                observed_blocks=sorted({_name(n) for n in names}) if isinstance(names, list) else None,
                completed_advancements=copy.deepcopy(actual.get('completed_advancements')),
                advancements_ready=actual.get('ready'),
                deaths=(progress or {}).get('deaths'), recovery=copy.deepcopy((progress or {}).get('recovery')))


def candidates(basis, *, reason=None, limit=3):
    inventory = basis['inventory']
    count = lambda name: (inventory or {}).get(name, 0)
    tier = max(basis['pick_tier'], basis['possible_pick_tier'])
    result = []
    def add(name):
        if name not in result: result.append(name)
    if reason in ('death', 'task_death') or basis['recovery']:
        add('recovery')
    if reason in ('task_stagnation', 'blocked'):
        add('explore')
    if reason == 'task_prerequisite_changed':
        add('repair')
    if any(type(basis[k]) in (int, float) and basis[k] <= threshold for k, threshold in (('health', 10), ('food', 10))):
        add('supplies')
    if inventory is None:
        add('observe')
    elif basis['tools'] and all(t['remaining'] is not None and t['remaining'] <= 5 for t in basis['tools']):
        add('repair')
    dimension = basis['dimension']
    if dimension in ('end', 'the_end', 'minecraft:the_end'):
        add('end')
    elif dimension in ('nether', 'the_nether', 'minecraft:the_nether'):
        if count('blaze_rod') * 2 + count('blaze_powder') < 12: add('blaze')
        if count('ender_pearl') + count('ender_eye') < 12: add('pearls')
        add('portal')
    elif inventory is not None:
        if count('ender_eye') or count('ender_pearl') and (count('blaze_rod') or count('blaze_powder')):
            add('stronghold')
        elif count('blaze_rod') or count('blaze_powder'):
            add('pearls')
        if tier >= 3 or count('obsidian') >= 10 or count('bucket') or count('lava_bucket'):
            add('portal')
        if tier < 4 and count('diamond') >= 3:
            add('repair')
        elif tier < 3 and (tier >= 2 or count('iron_ingot') >= 3 or count('raw_iron')):
            add('iron')
        elif tier < 2 and (count('copper_ingot') >= 3 or count('raw_copper') >= 3):
            add('copper')
        elif tier < 2 and (tier >= 1 or sum(count(n) for n in ('cobblestone', 'blackstone', 'cobbled_deepslate')) >= 3):
            add('stone')
        elif tier == 0:
            history = basis['completed_advancements'] or []
            if any(id in history for id in ('minecraft:story/mine_stone', 'minecraft:story/upgrade_tools', 'minecraft:story/iron_tools')):
                add('repair')
            add('wood')
        if tier == 2 and (count('copper_ingot') >= 3 or count('raw_copper') >= 3):
            add('copper')
        # Better tools skip inferior crafting, but may still need mined building/furnace supplies.
        if tier >= 2 and sum(count(n) for n in ('cobblestone', 'blackstone', 'cobbled_deepslate')) < 8 and not count('furnace'):
            add('stone')
    if type(basis['time_of_day']) in (int, float) and 13000 <= basis['time_of_day'] % 24000 < 23000:
        add('shelter')
    if basis['observed_blocks'] == []: add('explore')
    add('supplies')
    add('explore')
    return result[:limit]


class RuntimeHints:
    def __init__(self, config=None, *, log=lambda *_: None):
        self.config, self.log = settings(config), log
        self.active, self.offered = [], []
        self.basis, self.selection_basis = None, None
        self.reason = 'initial'
        self.last_signature, self.last_decisions, self.stagnant = None, 0, 0
        self.invalidated = None
        self.thinking_key = None
        self.last_return = None

    @property
    def enabled(self): return self.config['enabled']

    def snapshot(self):
        return copy.deepcopy({k: v for k, v in self.__dict__.items() if k != 'log'})

    def restore(self, value):
        if value['config'] != self.config:
            raise ValueError('Continuation runtime hints differ')
        self.__dict__.update(copy.deepcopy(value))

    def observe(self, observation, task):
        if not self.enabled or not task or task.get('status') != 'active': return
        current = facts(observation)
        previous = self.selection_basis
        if previous and any(id in self.active for id in ('stone', 'iron', 'copper')):
            required = 2 if any(id in self.active for id in ('iron', 'copper')) else 1
            old_tier = max(previous['pick_tier'], previous['possible_pick_tier'])
            current_tier = max(current['pick_tier'], current['possible_pick_tier'])
            if old_tier >= required and current['inventory'] is not None and current_tier < required:
                self.invalidated = 'task_prerequisite_changed'
        if previous and current['dimension'] is not None and previous['dimension'] is not None and current['dimension'] != previous['dimension']:
            self.invalidated = 'task_prerequisite_changed'
        # Count accepted Task decisions only, ignoring model retries and time stamps.
        signature = json.dumps(dict(inventory=current['inventory'], pick_tier=current['pick_tier'],
            dimension=current['dimension'], position=(observation or {}).get('position'),
            observed_blocks=current['observed_blocks']), sort_keys=True)
        decisions = task['decisions']
        if decisions > self.last_decisions:
            self.stagnant = self.stagnant + decisions-self.last_decisions if signature == self.last_signature else 0
        self.last_signature, self.last_decisions = signature, decisions
        if self.stagnant >= self.config['stagnation_decisions']:
            self.invalidated = 'task_stagnation'

    def select(self, payload, task):
        if not self.enabled: return
        try: value = json.loads(payload)
        except (TypeError, ValueError): value = {}
        ids = value.get('hint_ids', self.offered[:1]) if isinstance(value, dict) else []
        self.active = list(validate_ids(ids))
        self.selection_basis = copy.deepcopy(self.basis)
        self.invalidated, self.last_signature, self.last_decisions, self.stagnant = None, None, 0, 0
        task['runtime_hints'] = dict(**contract(self.config), selected_ids=self.active[:],
            entry_versions={id: ENTRIES[id]['version'] for id in self.active},
            selection_reason=self.reason, last_task=copy.deepcopy(self.last_return),
            selection_basis=copy.deepcopy(self.selection_basis))
        self.log('runtime_hint_selection', dict(task_id=task['task_id'], subgoal=value.get('subgoal') if isinstance(value, dict) else None,
            **copy.deepcopy(task['runtime_hints'])))

    def returned(self, reason, task):
        results = task.get('environment_results', [])
        last_error = (results[-1].get('error') or {}).get('code') if results else None
        self.last_return = dict(end_reason=reason,
            condition_state=task['condition_assessment']['state'], last_error=last_error)
        if reason == 'model_handoff' and last_error and self.last_return['condition_state'] != 'satisfied':
            reason = 'blocked'
        self.reason, self.thinking_key = reason, None

    def render(self, mode, observation, progress, task):
        if not self.enabled or mode == 'interrupt': return None
        self.basis = facts(observation, progress)
        if mode == 'thinking':
            # A Thinking entry holds its shortlist across malformed retries; capability changes can refresh it.
            key = json.dumps([task['task_id'] if task else None, self.reason,
                self.basis['pick_available'], self.basis['pick_tier'], self.basis['dimension'],
                self.basis['deaths'], self.basis['inventory'], self.basis['observed_blocks'],
                self.basis['completed_advancements'],
                [None if self.basis[k] is None else self.basis[k] <= 10 for k in ('health', 'food')]], sort_keys=True)
            if key != self.thinking_key:
                self.offered = candidates(self.basis, reason=self.reason, limit=self.config['max_candidates'])
                self.thinking_key = key
            ids = self.offered
            value = dict(version=VERSION, library_version=LIBRARY['version'], reason=self.reason,
                last_task=self.last_return,
                directory={id: entry['title'] for id, entry in ENTRIES.items()},
                candidate_ids=ids[:], previous_ids=self.active[:],
                instructions='Choose hint_ids (0-3 directory IDs) in the Task contract, including other directory entries if useful. Omitted uses the first candidate. Guidance is conditional, never proof or a required sequence. Verify missing observations; skip obsolete prerequisites.')
        else:
            ids = self.active
            value = dict(version=VERSION, library_version=LIBRARY['version'], selected_ids=ids[:])
        value['entries'] = [copy.deepcopy(ENTRIES[id]) for id in ids]
        value['minecraft_version'] = LIBRARY['minecraft_version']
        # Reserve the JSON-escaped message contribution, not just its inner text.
        encoded = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        if len(json.dumps(encoded, ensure_ascii=False)) + 24 > CONTEXT_CHARS:
            raise ValueError('Runtime hint library exceeds its context reservation')
        self.log('runtime_hint_context', dict(mode=mode, task_id=task['task_id'] if task else None,
            **contract(self.config), displayed_ids=ids[:], entry_versions={id: ENTRIES[id]['version'] for id in ids},
            selected_ids=self.active[:], reason=self.reason, last_task=copy.deepcopy(self.last_return),
            basis=copy.deepcopy(self.basis)))
        return value
