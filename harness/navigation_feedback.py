"""Bounded route-failure evidence using only existing Agent API reads."""
import asyncio
import math
from .runner import HarnessError


def is_path_failure(error):
    # Do not turn arbitrary action timeouts into pathfinding diagnoses.
    if getattr(error, 'details', {}).get('timeout_kind') == 'path_search':return True
    message = str(error).lower()
    return any(text in message for text in (
        'decide path to goal', 'no path to the goal', 'path ended outside'))


async def navigation_feedback(request, endpoint, body, error):
    partial = getattr(error, 'details', {})
    pickup = partial.get('incomplete_stage') == 'pickup'
    horizontal = endpoint == '/move_to' and 'y' not in body and {'x', 'z'} <= body.keys()
    feedback = dict(
        source='existing_agent_api_reads', endpoint=endpoint,
        failure_kind='search_timeout' if partial.get('timeout_kind') == 'path_search' or 'decide path to goal' in str(error).lower() else 'route_failure',
        reachability='undetermined', stage='pickup' if pickup else 'navigation_or_approach',
        goal_condition=(dict(kind='pickup_destination_not_reported') if pickup else
                        dict(kind='within_range', range=body.get('range'), axes='xz' if horizontal else 'xyz') if endpoint == '/move_to' else
                        dict(kind='approach_block', actual_standing_goal_not_reported=True)),
        observations=[], unavailable=['search_nodes', 'search_frontier', 'search_budget_ms',
                                      'movement_rules', 'complete_route'],
        evidence_scope='Post-failure block samples; these do not prove whether a complete route exists.')

    async def gather():
        status = await request('GET', '/status')
        feedback['dimension'] = status.get('dimension')
        feedback['current'] = dict(position=dict(zip(('x', 'y', 'z'), status['pos'])))
        if status.get('alive') is False or status.get('ready') is False:
            feedback['sampling'] = 'unavailable_after_life_change'
            return
        current = tuple(math.floor(v) for v in status['pos'])
        target = body.get('pos') if endpoint == '/dig' else [body.get(a) for a in ('x', 'y', 'z')]
        target = tuple(math.floor(v) for v in target) if target and all(type(v) in (int, float) for v in target) else None
        if target:
            feedback['requested_target'] = dict(position=dict(zip(('x', 'y', 'z'), target)))
        elif horizontal:
            feedback['requested_target'] = dict(position={axis: body[axis] for axis in ('x', 'z')},
                                                height='unconstrained')
        if pickup:
            feedback['observations'].append('The block was dug, but pickup is unfinished; the API does not report the failed pickup goal. The requested block is not necessarily the pickup destination.')
        columns = [('current', current)]
        columns.extend((direction, (current[0] + dx, current[1], current[2] + dz))
                       for direction, dx, dz in [('E', 1, 0), ('W', -1, 0), ('S', 0, 1), ('N', 0, -1)])
        if target:
            columns.append(('requested_target', target))
        points = {tuple((p[0], p[1] + dy, p[2])) for _, p in columns for dy in (-1, 0, 1)}

        async def read(p):
            try:
                block = await request('POST', '/get_block', {'pos': list(p)})
                return p, dict(position=dict(zip(('x', 'y', 'z'), p)), loaded=True,
                               block=block['name'], properties=block.get('properties', {}))
            except HarnessError as issue:
                return p, dict(position=dict(zip(('x', 'y', 'z'), p)),
                               loaded=False if issue.code == 'not_loaded' else None,
                               read_error=issue.code)

        tasks = [asyncio.create_task(read(p)) for p in sorted(points)]
        try:
            samples = dict(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        feedback['terrain'] = {label: {part: samples[(p[0], p[1] + dy, p[2])]
                                      for part, dy in [('support', -1), ('feet', 0), ('head', 1)]}
                               for label, p in columns}
        if target:
            feedback['requested_target']['sampled_blocks'] = {
                part: {k: v for k, v in sample.items() if k != 'position'}
                for part, sample in feedback['terrain']['requested_target'].items()}
        neighbors = feedback['terrain']
        air = {'air', 'cave_air', 'void_air'}
        occupied = {direction: {part: neighbors[direction][part]['block']
                               for part in ('feet', 'head')
                               if neighbors[direction][part].get('block') not in air | {None}}
                    for direction in ('N', 'E', 'S', 'W')}
        feedback['adjacent_non_air'] = {k: v for k, v in occupied.items() if v}
        if feedback['adjacent_non_air']:
            feedback['observations'].append('Adjacent feet/head cells contain non-air blocks; see adjacent_non_air for directions and registry names. Collision and alternative-height routes are not determined by these samples.')
        if any(sample.get('loaded') is False for sample in samples.values()):
            feedback['observations'].append('Some sampled cells are unloaded; their contents are unknown.')
        feedback['sampling'] = 'complete'

    try:
        await asyncio.wait_for(gather(), timeout=1.0)
    except Exception as issue:
        # Diagnostics must not replace the original error or confirmed partial effects.
        feedback['sampling'] = 'incomplete'
        feedback['sampling_error'] = getattr(issue, 'code', type(issue).__name__)
    return feedback
