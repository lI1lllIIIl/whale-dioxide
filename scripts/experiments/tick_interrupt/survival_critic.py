"""Reconstruct fixed-window returns and fit the frozen actor's linear value head."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re


from .survival_food import (ABANDON_LOOT_COST, LOOT_PROTOCOLS, OBJECTIVE_HOSTILE_REWARD, PROTOCOL, PROTOCOL_V2, PROTOCOL_V3,
                            PROTOCOL_V4, REWARD_SCHEMA_V2, THREE_GEAR_PROTOCOLS,
                            abandoned_target_loot, loot_target_types, score_outcome, with_objective_hostile_reward)
from .training_reward import stored_variant


HORIZON = 600
N_FRAMES = 16


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def historical_loot_abandoned(row, trace, opening, handoff):
    """Older worlds lack a loot ledger. Only return zero when the event was impossible."""
    if handoff is None:
        return False
    wanted = loot_target_types(row['objective'], row['mob_types'], row.get('requested_types', []))
    if not wanted:
        return False
    boundary_file = trace.parent/'boundary.json'
    if not boundary_file.is_file():
        return None
    endpoint = read(boundary_file).get('observation')
    if endpoint is None:
        return None
    # Identify the spawned individuals from their exact opening coordinates. A
    # matching live entity at the end proves it was alive when control returned.
    targets = []
    remaining = Counter(wanted)
    for mob, spawn in zip(row['mob_types'], row['mobs'], strict=True):
        if not remaining[mob]:
            continue
        pos = [float(v) for v in spawn.split()]
        matches = [e for e in opening['nearby_entities'] if e['name'] == mob and e['pos'] == pos]
        if len(matches) != 1:
            return None
        targets.append(matches[0]['id'])
        remaining[mob] -= 1
    if any(remaining.values()) or len(set(targets)) != len(targets):
        return None
    live = {e['id'] for e in endpoint['nearby_entities'] if (e.get('health') or 0) > 0}
    return False if set(targets) <= live else None


def v3_equipment(loadout, observation, armored, objective):
    """Match the actual opening to the three loadouts used in this calibration deck."""
    swords = loadout.get('swords')
    if (swords not in ([], ['stone_sword']) or loadout.get('bow') or loadout.get('shield')
            or loadout.get('arrows')):
        return None, 'v3_other_weapon_or_inventory'
    if not swords and objective == 'kill_hostile':
        return None, 'v3_unarmed_assigned_hostile'
    if not swords and armored:
        return None, 'v3_unarmed_armored'
    equipment = observation['equipment']
    if (equipment['best_sword'] != (swords[0] if swords else None) or equipment['has_shield']
            or equipment['has_bow'] or equipment['arrows']):
        return None, 'v3_opening_inventory_disagrees'
    return ('sword' if swords else 'empty') + ('_armored' if armored else '_unarmored'), None


def archive_episode(run, receipt, protocol=PROTOCOL):
    """Accept only the part of an old encounter with an identifiable new score."""
    from .retrain_data import MEAT, map_observation, split_site

    ep = read(receipt)
    if ep.get('split') == 'holdout' or not ep['site'].startswith('train_'):
        return None, 'nontraining_or_flat_site'
    if not ep['ticks']:
        return None, 'entry_rejected'
    trace = run / ep['trace']
    attempt = trace.parents[1]
    commands = (attempt / 'administrator-commands.jsonl').read_text()
    armor = ('iron_helmet', 'iron_chestplate', 'iron_leggings', 'iron_boots')
    if not all(re.search(r'armor\.' + slot + r' with ' + item + r'"', commands)
               for slot, item in zip(('head', 'chest', 'legs', 'feet'), armor)):
        return None, 'unverified_equipment'
    stats_path = attempt / 'vanilla-stats.json'
    if not stats_path.exists():
        return None, 'missing_vanilla_stats'
    vanilla = read(stats_path)['stats']
    if any(vanilla.get('minecraft:broken', {}).get('minecraft:'+item, 0) for item in armor):
        return None, 'uncertain_armor_break_tick'
    with trace.open() as stream:
        first = json.loads(next(stream))
        if not all(k in first['observation'] for k in ('equipment', 'bow_state', 'shield_state', 'food_state')):
            return None, 'incompatible_observation'
        frames = [first, *(json.loads(line) for line in stream)]
    if len(frames) != ep['ticks'] or any(i != f['tick'] for i, f in enumerate(frames)):
        raise ValueError(f'Incomplete trajectory in {trace}')
    follow = ep.get('handoff') or {}
    # The first physics callback opens frame 0. Handoff is dispatched inside
    # the final frame and death may arrive between callbacks. Other live
    # timeouts settle on the callback after the last policy frame.
    elapsed_ticks = ep['ticks'] + follow.get('ticks', 0) - int(bool(follow) or ep['dead'])
    if elapsed_ticks < HORIZON and not ep['dead']:
        return None, 'administratively_censored'
    dead = ep['dead'] and elapsed_ticks < HORIZON
    deaths = vanilla.get('minecraft:custom', {}).get('minecraft:deaths', 0)
    if bool(deaths) != ep['dead']:
        return None, 'death_receipt_disagrees'
    requested = ep.get('requested_types', [])
    if any(s in MEAT for s in requested):
        objective = 'hunt_animal'
    elif any(s in MEAT for s in ep['mob_types']):
        return None, 'unspecified_animal_goal'
    else:
        objective = 'survive'

    metadata = {}
    if protocol in THREE_GEAR_PROTOCOLS:
        from training.interrupt_scenarios import MOBS
        if any(mob in MOBS for mob in requested):
            if objective == 'hunt_animal':
                return None, 'v3_mixed_assignment'
            objective = 'kill_hostile'
        gear, reason = v3_equipment(ep['loadout'], first['observation'], True, objective)
        if reason:
            return None, reason
        metadata.update(equipment=gear, sword=True, armored=True,
                        source_protocol='legacy', behavior='prior_policy')

    before = frames[:HORIZON]
    total_kills = sum(vanilla.get('minecraft:killed', {}).values())
    if sum(f['kills'] for f in frames) + ep.get('post_handoff_kills', 0) != total_kills:
        return None, 'unreconciled_kills'
    after = total_kills - sum(f['kills'] for f in before)
    stats = vanilla
    if elapsed_ticks > HORIZON and after:
        # Untimed post-handoff events may lie on either side of tick 600.
        if ep.get('post_handoff_kills', 0):
            return None, 'untimed_post_handoff_kill'
        species = list(vanilla['minecraft:killed'])
        if len(species) != 1:
            return None, 'unattributed_kill_at_horizon'
        stats = dict(vanilla)
        stats['minecraft:killed'] = {species[0]: total_kills - after}
    labels = score_outcome(objective, requested, dead, stats)
    if elapsed_ticks > HORIZON and labels['food_success']:
        # Old files contain inventory pickup totals, not their tick timestamps.
        return None, 'untimed_meat_pickup'
    if protocol in LOOT_PROTOCOLS:
        if labels['food_success']:
            return None, 'unresolved_target_meat_provenance'
        # A handoff executed on or after tick 600 is outside the fixed window.
        active_handoff = ep.get('handoff') if frames[-1]['tick'] < HORIZON else None
        assignment = dict(ep, objective=objective)
        abandoned = historical_loot_abandoned(assignment, trace, frames[0]['observation'], active_handoff)
        if abandoned is None:
            return None, 'unresolved_target_loot_at_handoff'
        attribution = None
        if objective == 'kill_hostile':
            if any(stats.get('minecraft:killed', {}).get('minecraft:' + mob, 0) for mob in requested):
                return None, 'unresolved_historical_assigned_kill'
            # Zero same-species player kills proves no assigned UUID was player-killed.
            attribution = {'player_killed_targets': 0}
            metadata['assigned_kill_evidence'] = 'zero_vanilla_kills_of_requested_species'
        labels = score_outcome(objective, requested, dead, stats, protocol=protocol,
                               abandoned_loot=abandoned, target_loot_final=attribution)
    eligible = [f for f in before if not f['forced']]
    if not eligible:
        return None, 'no_dispatched_actions'
    if len(eligible) > N_FRAMES:
        eligible = [eligible[j*(len(eligible)-1)//(N_FRAMES-1)] for j in range(N_FRAMES)]
    return dict(source=f'{run.name}/{receipt.parent.name}', site=ep['site'], split=split_site(ep['site']),
                observation_ticks=elapsed_ticks, dead=dead, objective=objective,
                labels=labels, trace_sha256=digest(trace), **metadata,
                frames=[dict(tick=f['tick'], history=f['history'],
                             observation=map_observation(f['observation'], objective, armored=True))
                        for f in eligible]), None


def fixed_episode(directory, path, protocol, behavior='prior_policy'):
    from .retrain_data import IRON, has_v2_loot_observation, has_v4_melee_observation, split_site

    row = read(path)
    if row.get('protocol') not in (PROTOCOL, *LOOT_PROTOCOLS) or not row['site'].startswith('train_'):
        raise ValueError(f'Unrelated protocol or official evaluation site: {path}')
    if not row['ticks']:
        return None, 'entry_rejected'
    if not row['dead'] and row['observed_ticks'] != HORIZON:
        raise ValueError(f'Incomplete survival window in {path}')
    trace = directory / row['trace']
    vanilla = read(trace.parents[1]/'vanilla-stats.json')['stats']
    with trace.open() as stream:
        frames = [json.loads(line) for line in stream]
    if len(frames) != row['ticks'] or frames[-1]['tick'] != len(frames)-1:
        raise ValueError(f'Incomplete trajectory in {trace}')
    metadata = {}
    if protocol in THREE_GEAR_PROTOCOLS:
        armored = row['loadout']['armored']
        opening = frames[0]['observation']
        gear, reason = v3_equipment(row['loadout'], opening, armored, row['objective'])
        if reason:
            return None, reason
        if opening['survival_food']['armor'] != (IRON if armored else [None] * 4):
            raise ValueError(f'Opening armor disagrees with receipt in {path}')
        metadata.update(equipment=gear, source_protocol=row['protocol'], behavior=behavior)
    keys = row['objective'], row['requested_types'], row['dead'], vanilla
    abandoned = None
    if protocol in LOOT_PROTOCOLS:
        if row['protocol'] in LOOT_PROTOCOLS:
            if not all(has_v2_loot_observation(frame['observation']) for frame in frames):
                raise ValueError(f'Missing observed target item sources or pickups in {trace}')
            if protocol == PROTOCOL_V4 and not all(has_v4_melee_observation(frame['observation']) for frame in frames):
                raise ValueError(f'Missing observed v4 melee cooldown state in {trace}')
            abandoned = abandoned_target_loot(row['handoff'])
        else:
            abandoned = historical_loot_abandoned(row, trace, frames[0]['observation'], row['handoff'])
    kwargs = dict(abandoned_loot=abandoned, reward_variant=stored_variant(row), mob_types=row.get('mob_types'),
                  objective_hostile_reward=row.get('objective_hostile_reward', False))
    if row['protocol'] in LOOT_PROTOCOLS:
        kwargs['target_loot_final'] = row['target_loot_final']
        if 'target_loot_at_timeout' in row:
            kwargs['abandoned_at_timeout'] = abandoned_target_loot(None, timeout_snapshot=row['target_loot_at_timeout'])
    original = score_outcome(*keys, protocol=row['protocol'], **kwargs)
    if original != row['survival_food_outcome'] or row['reward'] != original['reward']:
        raise ValueError(f'Terminal reward inconsistency: {path}')
    if protocol in LOOT_PROTOCOLS and abandoned is None:
        return None, 'unresolved_target_loot_at_handoff'
    if protocol in LOOT_PROTOCOLS and row['protocol'] == PROTOCOL and original['food_success']:
        return None, 'unresolved_target_meat_provenance'
    outcome = score_outcome(*keys, protocol=protocol, **kwargs)
    eligible = [f for f in frames if not f['forced']]
    if not eligible:
        return None, 'no_dispatched_actions'
    if len(eligible) > N_FRAMES:
        eligible = [eligible[j*(len(eligible)-1)//(N_FRAMES-1)] for j in range(N_FRAMES)]
    return dict(source=f'{directory.name}/{path.parent.name}', split=split_site(row['site']),
                site=row['site'], dead=row['dead'], objective=row['objective'], labels=outcome,
                armored=row['loadout']['armored'], sword=bool(row['loadout']['swords']),
                trace_sha256=digest(trace), observation_ticks=row['observed_ticks'], **metadata,
                frames=[{k:f[k] for k in ('tick','history','observation')} for f in eligible]), None


def pack(runs, out, *, protocol=PROTOCOL, fixed_dirs=(), demonstration_dirs=(), scripted_runs=(), record_source=None, metadata=None,
         objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD):
    from .retrain_data import split_site
    from training.interrupt_metrics import atomic_json

    def records():
        if runs is not None:
            for run in sorted(runs.glob('interrupt-*')):
                for path in sorted(run.glob('train-*/receipt.json')):
                    yield run.name, archive_episode(run, path, protocol)
        for directory in fixed_dirs:
            for path in sorted(directory.glob('train-*/receipt.json')):
                yield directory.name, fixed_episode(directory, path, protocol)
        for directory in demonstration_dirs:
            manifest = read(directory/'actor-data.json')
            if manifest['protocol'] not in LOOT_PROTOCOLS:
                raise ValueError(f'Unexpected demonstration protocol in {directory}')
            for item in manifest['episodes']:
                if item.get('outcome') is None:
                    yield directory.name, (None, 'unsettled_demonstration_attempt')
                    continue
                path = directory/item['name']/'receipt.json'
                row = read(path)
                if (item['site'] != row['site'] or item['split'] != split_site(row['site'])
                        or row['protocol'] != manifest['protocol'] or item['objective'] != row['objective']
                        or item['loadout'] != row['loadout'] or item['outcome'] != row['survival_food_outcome']):
                    raise ValueError(f'Demonstration manifest and native receipt disagree: {path}')
                yield directory.name, fixed_episode(directory, path, protocol, behavior='scripted')
        for directory in scripted_runs:
            for path in sorted(directory.glob('*/receipt.json')):
                if read(path)['protocol'] != protocol:
                    raise ValueError(f'Scripted {protocol} collection contains another protocol: {path}')
                yield directory.name, fixed_episode(directory, path, protocol, behavior='scripted')

    out.mkdir(parents=True, exist_ok=True)
    data = out/'replay.jsonl.gz'
    tmp = out/'replay.tmp.gz'
    omitted, sources = Counter(), Counter()
    splits = defaultdict(Counter)
    groups = defaultdict(Counter)
    seen, site_sets = set(), defaultdict(set)
    with tmp.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=5, mtime=0) as dest:
        for name, (ep,reason) in (record_source or records)():
            if reason:
                omitted[reason] += 1
                continue
            if ep['trace_sha256'] in seen:
                omitted['duplicate_trajectory'] += 1
                continue
            seen.add(ep['trace_sha256'])
            if objective_hostile_reward:
                ep['labels'] = with_objective_hostile_reward(ep['labels'], ep['objective'], objective_hostile_reward)
            source = ep['split']
            site_sets[source].add(ep['site'])
            summary = splits[source]
            summary['episodes'] += 1
            summary['frames'] += len(ep['frames'])
            summary['deaths'] += ep['dead']
            summary['hostile_kills'] += ep['labels']['hostile_kills']
            summary['food_success'] += int(ep['labels']['food_success'])
            if protocol in LOOT_PROTOCOLS:
                summary['abandoned_target_loot_handoffs'] += ep['labels']['abandoned_target_loot_handoffs']
                summary['abandoned_target_loot_penalty'] += ep['labels']['abandoned_target_loot_penalty']
                summary['frames_missing_item_drops'] += sum(
                    'item_drops' not in f['observation']['survival_food'] for f in ep['frames'])
            summary[ep['objective']] += 1
            if protocol in THREE_GEAR_PROTOCOLS:
                group = (source, ep['source_protocol'], ep['behavior'], ep['equipment'], ep['objective'])
                totals = groups[group]
                totals.update(episodes=1, frames=len(ep['frames']), deaths=int(ep['dead']),
                              hostile_kills=ep['labels']['hostile_kills'], food_success=int(ep['labels']['food_success']),
                              assigned_hostile_success=int(ep['labels'].get('assigned_hostile_success', False)),
                              abandoned=ep['labels']['abandoned_target_loot_handoffs'])
            sources[name] += 1
            dest.write((json.dumps(ep, ensure_ascii=False, separators=(',', ':'))+'\n').encode())
        if set(splits) != {'train', 'valid', 'test'}:
            raise ValueError(f'Missing site partition: {list(splits)}')
    tmp.replace(data)
    report = dict(protocol=protocol, horizon_ticks=HORIZON, frames_per_episode_max=N_FRAMES, data_sha256=digest(data),
                  splits=splits, sites={k:sorted(v) for k,v in site_sets.items()}, by_run=sources,
                  exclusions=omitted, context=('natural past training worlds with verified iron armor' if not fixed_dirs
                                               else 'natural training worlds with archived fixed-window encounters'))
    if protocol in LOOT_PROTOCOLS:
        report.update(reward_schema=REWARD_SCHEMA_V2, abandoned_target_loot_cost=ABANDON_LOOT_COST)
    if protocol in THREE_GEAR_PROTOCOLS:
        from .retrain_data import version_fields
        report.update(version_fields(protocol))
        report['groups'] = [dict(zip(('split','source_protocol','behavior','equipment','objective'), key), **value)
                            for key,value in sorted(groups.items())]
    report.update(metadata or {})
    if objective_hostile_reward:
        report['objective_hostile_reward'] = objective_hostile_reward
    atomic_json(out/'data.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def incompatible_action(trace, objective, scope):
    """Check every executed action through the episode's return horizon, before frame subsampling."""
    from .action_scope import allows_label
    from .retrain_data import map_observation

    with trace.open() as stream:
        for line in stream:
            frame = json.loads(line)
            if frame['tick'] >= HORIZON:
                break
            if frame['forced']:
                continue
            obs = frame['observation']
            if 'survival_food' not in obs:
                obs = map_observation(obs, objective, armored=True)
            if not allows_label(frame['action'], obs, scope):
                return dict(tick=frame['tick'], action=frame['action'])
    return None


def pack_scope(archive, prior_collection, out, scope):
    """Prepare off-policy historical targets from the verified unrestricted V3 replay and policy collection."""
    from .action_scope import stamp, stored_scope
    from .retrain_data import split_site, version_fields

    evidence = read(archive/'data.json')
    replay = archive/'replay.jsonl.gz'
    study = archive.parent
    if (evidence['protocol'] != PROTOCOL_V3 or evidence['data_sha256'] != digest(replay)
            or stored_scope(evidence) is not None
            or any(evidence.get(k) != v for k,v in version_fields(PROTOCOL_V3).items())):
        raise ValueError('Expected verified unrestricted V3 historical replay')
    collection = read(prior_collection/'collection.json')['config']
    if (collection['protocol'] != PROTOCOL_V3 or stored_scope(collection) is not None
            or any(collection.get(k) != v for k,v in version_fields(PROTOCOL_V3).items())):
        raise ValueError('Prior policy collection has a different original protocol or scope')
    excluded_actions = []
    retained_by_behavior = Counter()
    def checked(episode, directory, receipt):
        row = read(receipt)
        trace = directory/row['trace']
        if (digest(trace) != episode['trace_sha256'] or split_site(row['site']) != episode['split']
                or not row['site'].startswith('train_') or row['site'] != episode['site']):
            raise ValueError(f'Original training receipt differs from replay: {receipt}')
        if stored_scope(row) is not None:
            raise ValueError(f'Unexpected action scope on historical receipt: {receipt}')
        invalid = incompatible_action(trace, episode['objective'], scope)
        if invalid is not None:
            excluded_actions.append(dict(source=episode['source'], split=episode['split'],
                                         trace_sha256=episode['trace_sha256'], **invalid))
            return None, 'restricted_action_in_trajectory'
        episode.update(source_action_scope='unrestricted', domain='history')
        retained_by_behavior[episode['behavior']] += 1
        return episode, None

    def records():
        with gzip.open(replay,'rt') as stream:
            for line in stream:
                episode = json.loads(line)
                run, name = episode['source'].split('/',1)
                if episode['source_protocol'] == 'legacy':
                    directory = study.parent/run
                elif episode['behavior'] == 'scripted':
                    directory = study/run
                else:
                    directory = study/'results/runs/fresh4l'/run
                yield run, checked(episode, directory, directory/name/'receipt.json')
        for receipt in sorted(prior_collection.glob('train-*/receipt.json')):
            row = read(receipt)
            if row['protocol'] != PROTOCOL_V3 or row['action_selection'] != 'sample_t1':
                raise ValueError(f'Expected unrestricted V3 training-policy game at {receipt}')
            episode, reason = fixed_episode(prior_collection, receipt, PROTOCOL_V3)
            if episode is not None:
                episode['source'] = 'v3-policy/' + episode['source']
                episode['behavior_checkpoint_sha256'] = collection['checkpoint']
                episode, reason = checked(episode, prior_collection, receipt)
            yield 'v3-policy/critic-collect', (episode, reason)
    metadata = dict(**stamp(scope), source_archive_sha256=evidence['data_sha256'],
                    prior_v3_collection_sha256=digest(prior_collection/'collection.json'),
                    prior_v3_policy_sha256=collection['checkpoint'],
                    context='Off-policy unrestricted training-site encounters with no forbidden dispatched actions through return horizon',
                    excluded_actions=excluded_actions, unrestricted_history_by_behavior=retained_by_behavior)
    mode = (OBJECTIVE_HOSTILE_REWARD if evidence.get('objective_hostile_reward')
            or collection.get('objective_hostile_reward') else False)
    pack(None,out,protocol=PROTOCOL_V3,record_source=records,metadata=metadata,objective_hostile_reward=mode)


def fresh_episodes(directory, version, parent_sha256, protocol=PROTOCOL, scope=None):
    from .action_scope import stored_scope
    collection = read(directory/'collection.json')
    if stored_scope(collection['config']) != scope:
        raise ValueError(f'Fresh calibration collection used a different action scope: {directory}')
    if collection['config']['checkpoint'] != parent_sha256:
        raise ValueError(f'Fresh game collection used different actor weights: {directory}')
    paths = sorted(directory.glob('*/receipt.json'))
    if protocol in THREE_GEAR_PROTOCOLS:
        from .retrain_data import version_fields
        rounds = collection['config']['rounds']
        if (len(set(rounds)) != 2 or len(rounds) != 2 or collection['config'].get('protocol') != protocol
                or any(collection['config'].get(k) != v for k,v in version_fields(protocol).items())):
            raise ValueError(f'Invalid {protocol} calibration sampling plan in {directory}')
        expected = {f'train-{r}-{i:02d}' for r in rounds for i in range(16)}
        if {p.parent.name for p in paths} != expected:
            raise ValueError(f'Incomplete pair of sixteen-encounter calibration decks in {directory}')
    for path in paths:
        row = read(path)
        if stored_scope(row) != scope:
            raise ValueError(f'Fresh calibration receipt has a different action scope: {path}')
        if scope is not None and (row['action_selection'] != 'sample_t1' or
                incompatible_action(directory/row['trace'], row['objective'], scope) is not None):
            raise ValueError(f'Current trajectory did not obey the restricted stochastic policy: {path}')
        if row['version'] != version or row['protocol'] != protocol:
            raise ValueError(f'Calibration trajectory belongs to another policy or protocol in {path}')
        if row.get('objective_hostile_reward', False) != collection['config'].get('objective_hostile_reward', False):
            raise ValueError(f'Calibration trajectory uses a different reward mode in {path}')
        ep, reason = fixed_episode(directory, path, protocol, behavior='current_policy')
        if ep is None:
            if reason in ('entry_rejected','no_dispatched_actions') and protocol not in THREE_GEAR_PROTOCOLS:
                continue
            raise ValueError(f'Could not resolve fresh trajectory in {path}: {reason}')
        ep['domain'] = 'current'
        if scope is not None:
            ep['source_action_scope'] = scope
        yield ep


def raw_identity(saved):
    """Hash the frozen model identity and tensors; reward metadata changes do not affect action probabilities."""
    import torch
    model = {k:saved[k] for k in ('revision','actions','first_action_id','contextual_value','lora_layers',
                                  'observation_schema','encounter_schema','protocol','action_scope','action_scope_schema')}
    actor = hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode())
    value = hashlib.sha256()
    for name,tensor in sorted(saved['params'].items()):
        target = value if name.startswith('value.') else actor
        target.update(json.dumps([name,str(tensor.dtype),list(tensor.shape)]).encode())
        target.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return dict(actor_sha256=actor.hexdigest(), starting_value_sha256=value.hexdigest(), version=saved['version'])


def pack_reward(archive, r4, out):
    import torch
    from .action_scope import NO_BLOCKS, stamp, stored_scope
    from .training_reward import is_pure_hunt, relabel_outcome, reward_fields, stored_variant

    variant = 'pure_hunt_survival_zero_v1'
    study = archive.parent
    evidence = read(archive/'data.json')
    replay = archive/'replay.jsonl.gz'
    if (evidence['protocol'] != PROTOCOL_V3 or stored_scope(evidence) != NO_BLOCKS or stored_variant(evidence) is not None
            or digest(replay) != evidence['data_sha256']):
        raise ValueError('Expected frozen V3/R4 full-ban historical replay with original rewards')
    raw = r4/'fresh/checkpoint.pt'
    saved = torch.load(raw,map_location='cpu',weights_only=True)
    if stored_scope(saved) != NO_BLOCKS or stored_variant(saved) is not None or saved['version'] != 0:
        raise ValueError('Expected original R4 full-ban unupdated raw actor')
    prior_fit = read(r4/'critic/fit.json')
    raw_sha = digest(raw)
    if prior_fit['source_sha256'] != raw_sha or prior_fit['data_sha256'] != evidence['data_sha256']:
        raise ValueError('Original R4 fit differs from historical package or actor')
    verified = {item['trace_sha256']:item for item in prior_fit['fresh_sources']}
    if len(verified) != 32:
        raise ValueError('Original R4 calibration did not have 32 distinct policy encounters')
    counted = defaultdict(Counter)
    unidentified = []
    seen_current = set()
    replay_checks = Counter()
    def relabel(ep, directory, receipt):
        row = read(receipt)
        trace = directory/row['trace']
        if (digest(trace) != ep['trace_sha256'] or row['site'] != ep['site']
                or ep['objective'] != row['objective'] or not row['site'].startswith('train_')):
            raise ValueError(f'Native receipt not matched to its training trajectory: {receipt}')
        mobs = row.get('mob_types')
        if not isinstance(mobs,list) or not mobs or len(mobs) != len(row['mobs']):
            unidentified.append(dict(source=ep['source'], split=ep['split'], domain=ep['domain']))
            return None,'unknown_opening_mob_types'
        prior = ep['labels']
        outcome = relabel_outcome(prior, ep['objective'], mobs, variant)
        pure = is_pure_hunt(ep['objective'], mobs)
        expected_delta = -int(pure and prior['survived'])
        if (set(prior) != set(outcome) or any(outcome[k] != value + (expected_delta if k in ('reward','survival_reward') else 0)
                for k,value in prior.items())):
            raise ValueError(f'Unexpected component differences in {receipt}')
        ep.update(original_labels=prior, labels=outcome, opening_mob_types=mobs, pure_hunt=pure,
                  source_receipt_sha256=digest(receipt))
        totals = counted[ep['domain']+'_'+ep['split']]
        totals.update(episodes=1, pure_hunt=int(pure), pure_hunt_survived=int(pure and prior['survived']),
                      pure_hunt_food_success=int(pure and prior['food_success']),
                      return_delta=expected_delta, deaths=int(ep['dead']))
        if ep['domain'] == 'current':
            selected = {frame['tick']:frame for frame in ep['frames']}
            with trace.open() as stream:
                for line in stream:
                    frame = json.loads(line)
                    mask = frame['slots']
                    if not isinstance(mask,list) or len(mask)!=2 or mask[1] != 0 or not isinstance(mask[0],int):
                        raise ValueError(f'Original actor had a different legal action mask in {trace}')
                    if not frame['forced'] and saved['actions'][frame['a']] != frame['action']:
                        raise ValueError(f'Dispatched action and token index disagree in {trace}')
                    replay_checks['real_game_frames'] += 1
                    replay_checks['unforced_actions'] += int(not frame['forced'])
                    if frame['tick'] in selected:
                        selected[frame['tick']].update(source_ids=frame['ids'],source_slots=mask)
            replay_checks['selected_frames'] += len(selected)
        return ep, None

    def records():
        with gzip.open(replay,'rt') as stream:
            for line in stream:
                ep=json.loads(line)
                parts=ep['source'].split('/')
                if ep['source_action_scope'] != 'unrestricted' or ep['domain'] != 'history':
                    raise ValueError(f"Unexpected original history behavior: {ep['source']}")
                if parts[0]=='v3-policy':
                    directory=study/'v3-results/runs/fresh4l-v3/critic-collect'
                elif ep['source_protocol']=='legacy':
                    directory=study.parent/parts[0]
                elif ep['behavior']=='scripted':
                    directory=study/parts[0]
                else:
                    directory=study/'results/runs/fresh4l'/parts[0]
                yield '/'.join(parts[:-1]), relabel(ep,directory,directory/parts[-1]/'receipt.json')
        collector = r4/'critic-collect'
        for ep in fresh_episodes(collector, saved['version'], raw_sha, PROTOCOL_V3, NO_BLOCKS):
            signed = verified.get(ep['trace_sha256'])
            if signed is None or any(signed[k] != ep[k] for k in ('site','split','source','labels','objective','armored','sword')):
                raise ValueError(f"Original R4 calibration did not use {ep['source']}")
            seen_current.add(ep['trace_sha256'])
            name=ep['source'].split('/')[-1]
            ep['source'] = 'r4-full-ban/' + ep['source']
            result, reason = relabel(ep, collector, collector/name/'receipt.json')
            if reason:
                raise ValueError(f'Original actor calibration has ambiguous opening: {name}')
            yield 'r4-full-ban/critic-collect', (result,reason)
        if seen_current != set(verified):
            raise ValueError('Original R4 policy collection and verified trajectories differ')

    current = dict(original_checkpoint_sha256=raw_sha, raw_identity=raw_identity(saved),
                   original_fit_sha256=digest(r4/'critic/fit.json'),
                   original_collection_sha256=digest(r4/'critic-collect/collection.json'), episodes=len(verified),
                   collection='relabelled actual R4 unupdated actor rollouts', replay_checks=replay_checks)
    metadata = dict(**reward_fields(PROTOCOL_V3,variant), **stamp(NO_BLOCKS), source_archive_sha256=evidence['data_sha256'],
                    source_archive_manifest_sha256=digest(archive/'data.json'), current_policy_relabel=current,
                    reward_changes=counted, unresolved_openings=unidentified,
                    context='Original R4 training-site games relabelled from actual encounter species; no R5 games collected here')
    pack(None,out,protocol=PROTOCOL_V3,record_source=records,metadata=metadata,objective_hostile_reward=False)


def fit(parent, data, out, fresh_dirs=(), *, allow_constant=False):
    import torch
    from .action_scope import stamp, stored_scope
    from .training_reward import reward_fields, stored_variant
    from .flat_long import restore_policy
    from training.interrupt_metrics import atomic_json

    evidence = read(data/'data.json')
    if digest(data/'replay.jsonl.gz') != evidence['data_sha256']:
        raise ValueError('Replay file and provenance differ')
    parent_sha256 = digest(parent)
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    if saved.get('contextual_value') or saved.get('lora_layers') != 4:
        raise ValueError('Expected the fresh four-layer actor with a linear hidden-state critic')
    protocol = saved['protocol']
    scope = stored_scope(saved)
    variant = stored_variant(saved)
    if variant != stored_variant(evidence):
        raise ValueError('Critic replay and actor use different reward variants')
    reused_current = evidence.get('current_policy_relabel')
    if variant is not None:
        if not reused_current or reused_current['episodes'] != 32 or fresh_dirs:
            raise ValueError('The paired R5 initial calibration uses the exact 32 relabelled original actor games')
        if raw_identity(saved) != reused_current['raw_identity']:
            raise ValueError('The actor tensors, version or legal-action contract differ from the original R4 sampler')
    has_current = bool(reused_current or fresh_dirs)
    if scope != stored_scope(evidence):
        raise ValueError('Calibration replay was not prepared for the checkpoint action scope')
    if protocol in LOOT_PROTOCOLS and evidence.get('reward_schema') != reward_fields(protocol,variant)['reward_schema']:
        raise ValueError('V2 replay lacks target-loot reward attribution')
    if protocol in LOOT_PROTOCOLS and not has_current:
        raise ValueError('V2 needs current-policy encounters for full-observation validation and testing')
    if protocol in THREE_GEAR_PROTOCOLS:
        from .retrain_data import split_site, version_fields
        if any(evidence.get(k) != v or saved.get(k) != v for k,v in reward_fields(protocol,variant).items()):
            raise ValueError(f'{protocol} calibration deck or parent checkpoint identity differs')
    if protocol != evidence.get('protocol', PROTOCOL):
        raise ValueError('Replay rewards and critic policy use different protocols')
    policy, _ = restore_policy(saved)
    out.mkdir(parents=True, exist_ok=True)
    examples = defaultdict(lambda: [[], [], []])
    counts = defaultdict(Counter)
    historical_indices = defaultdict(list)
    outcome_indices = defaultdict(list)
    current_sources = []
    seen_sha = set()
    sites = defaultdict(set)
    def episodes():
        with gzip.open(data/'replay.jsonl.gz', 'rt', encoding='utf8') as stream:
            yield from map(json.loads, stream)
        for directory in fresh_dirs:
            yield from fresh_episodes(directory, saved['version'], parent_sha256, protocol, scope)
    with torch.no_grad():
        for idx, ep in enumerate(episodes()):
            if ep['trace_sha256'] in seen_sha:
                continue
            seen_sha.add(ep['trace_sha256'])
            ep['labels'] = with_objective_hostile_reward(ep['labels'], ep['objective'])
            split, domain = ep['split'], ep.get('domain', 'history')
            if scope is not None and ep.get('source_action_scope') != (scope if domain == 'current' else 'unrestricted'):
                raise ValueError(f"Wrong calibration behavior action scope in {ep['source']}")
            sites[split].add(ep['site'])
            x, y, w = examples[split, domain]
            if variant is not None:
                scenario = 'pure_hunt' if ep['pure_hunt'] else 'other'
                outcome_indices[split,domain,scenario].extend(range(len(x),len(x)+len(ep['frames'])))
                counts[split,domain][scenario+'_episodes'] += 1
            if protocol in THREE_GEAR_PROTOCOLS:
                if (not ep['site'].startswith('train_') or split_site(ep['site']) != split
                        or ep['equipment'] not in ('empty_unarmored','sword_unarmored','sword_armored')
                        or (ep['objective'] == 'kill_hostile' and not ep['sword'])):
                    raise ValueError(f"Off-deck calibration episode {ep['source']}")
                if domain == 'history':
                    indices = range(len(x), len(x) + len(ep['frames']))
                    historical_indices[split, ep['behavior']].extend(indices)
                    historical_indices[split, ep['source_protocol'] + '_' + ep['behavior']].extend(indices)
                counts[split, domain][ep['equipment'] + '/' + ep['objective']] += 1
            encoded = []
            for f in ep['frames']:
                ids, slots = policy.encode(f['observation'], f['history'])
                if variant is not None and domain == 'current' and (ids != f['source_ids'] or slots != f['source_slots']):
                    raise ValueError(f"Re-encoded tokens or legal actions differ at {ep['source']} frame {f['tick']}")
                encoded.append((ids, slots, None))
            from .policy import NOGRAD_BATCH
            for start in range(0, len(encoded), NOGRAD_BATCH):
                chunk = encoded[start:start + NOGRAD_BATCH]
                _, hiddens = policy.forward_batch(*policy.batch_inputs(chunk), return_hidden=True)
                for row_h in hiddens.cpu():
                    x.append(row_h)
                    y.append(ep['labels']['reward'])
                    w.append(1. / len(ep['frames']))
            counts[split, domain].update(dict(episodes=1,frames=len(ep['frames']), deaths=int(ep['dead']),
                hostile_kills=ep['labels']['hostile_kills'],food_success=int(ep['labels']['food_success'])))
            if protocol in LOOT_PROTOCOLS:
                counts[split, domain]['abandoned_target_loot_handoffs'] += ep['labels']['abandoned_target_loot_handoffs']
                counts[split, domain]['abandoned_target_loot_penalty'] += ep['labels']['abandoned_target_loot_penalty']
            if domain == 'current':
                counts[split, domain]['armored' if ep['armored'] else 'unarmored']+=1
                counts[split, domain][ep['objective']]+=1
                current_sources.append({k:ep[k] for k in ('source','trace_sha256','split','site',
                                                          'armored','sword','objective','labels')})
            if (idx+1)%50 == 0:
                print('critic episodes encoded',idx+1, flush=True)
    if sum(map(len, sites.values())) != len(set().union(*sites.values())):
        raise ValueError('Physical site used in multiple calibration splits')
    if has_current and not all(counts[s,'current']['episodes'] for s in ('train','valid','test')):
        raise ValueError(f'New protocol lacks an accepted encounter in each partition: {dict(counts)}')
    parts = {(s,d):(torch.stack(x).double(),torch.tensor(y,dtype=torch.float64),
                    torch.tensor(w,dtype=torch.float64)) for (s,d),(x,y,w) in examples.items()}
    samples = {f'{s}_{d}':triplet for (s,d),triplet in parts.items()}
    for split in ('train','valid','test'):
        pieces = [t for (s,d),t in parts.items() if s==split]
        samples[split] = tuple(torch.cat([part[i] for part in pieces]) for i in range(3))
    for (s,behavior), indices in historical_indices.items():
        samples[f'{s}_{behavior}'] = tuple(t[indices] for t in parts[s,'history'])
    for (s,domain,scenario), indices in outcome_indices.items():
        samples[f'{s}_{domain}_{scenario}'] = tuple(t[indices] for t in parts[s,domain])
    x, y, weights = samples['train']
    # Give the current policy half of the fit when available. Per-episode
    # weighting within each source prevents long historical traces dominating.
    if ('train','current') in parts:
        weights = torch.cat([t[2]/t[2].sum() for (s,d),t in parts.items() if s=='train'])
    weights = weights/weights.sum()
    mean_x = weights @ x
    mean_y = weights @ y
    centered = x - mean_x
    scale = ((weights[:,None] * centered.square()).sum(0)).sqrt().clamp_min(1.e-8)
    features = centered / scale
    gram = features.T @ (weights[:,None]*features)
    xy = features.T @ (weights*(y-mean_y))
    vals, basis = torch.linalg.eigh(gram)
    vals = vals.clamp_min(0.)
    project = basis.T @ xy

    def metrics(split, coef, bias):
        xx, yy, ww = samples[split]
        pred = xx@coef + bias
        ww = ww/ww.sum()
        err = pred-yy
        variance = 0.0 if torch.all(yy == yy[0]) else float(ww @ (yy - ww@yy).square())
        mse = float(ww @ err.square())
        return dict(rmse=mse**.5, mae=float(ww @ err.abs()), bias=float(ww @ err),
                    r_squared=1-mse/variance if variance else None)

    def candidate(strength):
        if strength is None:
            return torch.zeros_like(mean_x),mean_y
        beta = basis @ (project / (vals+strength))
        c = beta/scale
        return c, mean_y-mean_x@c

    old = (policy.value.weight.detach().cpu().flatten().double(),
           policy.value.bias.detach().cpu().double().item())
    baseline = {s:metrics(s,*old) for s in samples}
    candidates=[]
    strengths = (None, 0.001, 0.01, 0.1, 1., 10., 100.)
    for strength in strengths:
        c,b = candidate(strength)
        candidates.append(dict(ridge=strength, train=metrics('train',c,b), valid=metrics('valid',c,b)))
    selection = 'valid_current' if has_current else 'valid'
    if has_current:
        for row in candidates:
            row[selection] = metrics(selection, *candidate(row['ridge']))
    best = min(candidates, key=lambda row:row[selection]['rmse'])
    if best['ridge'] is None and not allow_constant:
        raise ValueError('Critic fit collapsed to a constant predictor (selected ridge=None); '
                         'include diverse success/failure outcomes before PPO')
    coef,bias = candidate(best['ridge'])
    # These are exact solutions for the frozen hidden states. The first-order
    # residual verifies the optimizer condition independently of held-out error.
    residual = None
    if best['ridge'] is not None:
        beta = coef*scale
        residual = float(torch.linalg.vector_norm(gram@beta+best['ridge']*beta-xy)
                         / torch.linalg.vector_norm(xy).clamp_min(1.e-12))
        if residual > 1.e-7:
            raise ArithmeticError(f'Ridge solve did not converge: {residual}')
    saved['params']['value.weight'] = coef.float().view_as(saved['params']['value.weight'])
    saved['params']['value.bias'] = bias.float().view_as(saved['params']['value.bias'])
    saved['objective_hostile_reward'] = OBJECTIVE_HOSTILE_REWARD
    saved['critic_ridge'] = best['ridge']
    ids = dict(zip(saved['params'], saved['optimizer']['param_groups'][0]['params'], strict=True))
    for name in ('value.weight','value.bias'):
        saved['optimizer']['state'].pop(ids[name],None)
    target = out/'checkpoint.pt'
    tmp = out/'checkpoint.tmp'
    torch.save(saved,tmp)
    tmp.replace(target)
    report = dict(method='closed-form episode-weighted linear ridge on frozen actor features',
                  source_checkpoint=str(parent), source_sha256=parent_sha256, checkpoint_sha256=digest(target),
                  data_sha256=evidence['data_sha256'], archive_splits=evidence['splits'],
                  fresh_sources=current_sources, calibration={f'{s}_{d}':v for (s,d),v in counts.items()},
                  selection=selection, weighting='equal domains for fit, equal episodes within domain',
                  relative_normal_equation_residual=residual, converged=True, version=saved['version'],
                  baseline=baseline, path=candidates, selected=best['ridge'], objective_hostile_reward=OBJECTIVE_HOSTILE_REWARD,
                  selected_metrics={s:metrics(s, saved['params']['value.weight'].double().flatten(),
                                               saved['params']['value.bias'].double().item()) for s in samples})
    if protocol in LOOT_PROTOCOLS:
        report.update(reward_schema=REWARD_SCHEMA_V2, abandoned_target_loot_cost=ABANDON_LOOT_COST)
    if protocol in THREE_GEAR_PROTOCOLS:
        report.update(protocol=protocol, **reward_fields(protocol,variant))
    if scope is not None:
        report.update(stamp(scope), historical_action_scope='unrestricted')
    if reused_current:
        report['archive_splits'] = {s:dict(counts[s,'history']) for s in ('train','valid','test')}
        report['current_policy_relabel'] = reused_current
        report['pure_hunt_episodes'] = {k:v['pure_hunt'] for k,v in evidence['reward_changes'].items()}
    atomic_json(out/'fit.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest='command',required=True)
    build=cmds.add_parser('pack')
    build.add_argument('runs',type=Path)
    build.add_argument('output',type=Path)
    for command in ('pack-v2', 'pack-v3', 'pack-v4'):
        build=cmds.add_parser(command)
        build.add_argument('ppo',type=Path,help='Prior protocol PPO directory containing train-*/receipt.json')
        build.add_argument('output',type=Path)
        build.add_argument('--legacy',type=Path,help='Also relabel original historical training runs')
        build.add_argument('--also',type=Path,action='append',default=[],help='Additional archived training receipts')
        if command in ('pack-v3', 'pack-v4'):
            build.add_argument('--demonstrations',type=Path,action='append',default=[],
                               help='Frozen scripted training-site episodes with actor-data.json')
            build.add_argument('--scripted-run',type=Path,action='append',default=[],
                               help='Native V3/V4 scripted training encounters, including deaths and abandoned loot')
    restricted=cmds.add_parser('pack-scope')
    restricted.add_argument('archive',type=Path)
    restricted.add_argument('prior_collection',type=Path)
    restricted.add_argument('output',type=Path)
    restricted.add_argument('--scope',required=True)
    paired=cmds.add_parser('pack-reward')
    paired.add_argument('archive',type=Path)
    paired.add_argument('r4_run',type=Path)
    paired.add_argument('output',type=Path)
    train=cmds.add_parser('fit')
    train.add_argument('parent',type=Path)
    train.add_argument('data',type=Path)
    train.add_argument('output',type=Path)
    train.add_argument('--fresh-dir', type=Path, action='append', default=[])
    train.add_argument('--allow-constant', action='store_true')
    args=parser.parse_args()
    if args.command=='pack':
        pack(args.runs,args.output)
    elif args.command=='pack-reward':
        pack_reward(args.archive,args.r4_run,args.output)
    elif args.command=='pack-scope':
        pack_scope(args.archive,args.prior_collection,args.output,args.scope)
    elif args.command in ('pack-v2','pack-v3','pack-v4'):
        protocol = {'pack-v2': PROTOCOL_V2, 'pack-v3': PROTOCOL_V3, 'pack-v4': PROTOCOL_V4}[args.command]
        pack(args.legacy, args.output, protocol=protocol, fixed_dirs=[args.ppo, *args.also],
             demonstration_dirs=getattr(args,'demonstrations',[]), scripted_runs=getattr(args,'scripted_run',[]))
    else:
        fit(args.parent,args.data,args.output,args.fresh_dir,allow_constant=args.allow_constant)


if __name__=='__main__':
    main()
