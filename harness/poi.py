"""Named points in the current rollout's shared Minecraft world."""
from copy import deepcopy
from math import floor

from .game_tools import ACTION_OPTIONS, tool

NAME = dict(type='string', minLength=1, maxLength=64)
TOOLS = [
    tool('record_poi', 'Save your current grounded feet position and dimension under a name. Names are shared by Thinking and Task in this world. An existing name keeps its original position.', name=NAME),
    tool('list_pois', 'List saved POI names, absolute xyz player-feet positions and dimensions.'),
    tool('navigate_to_poi', 'Navigate to a saved POI by exact name using its full xyz. If the route is blocked, inspect and navigate through reachable waypoints.', required=['name'], name=NAME, **ACTION_OPTIONS),
]
TOOL_NAMES = {entry['name'] for entry in TOOLS}


class PointsOfInterest:
    def __init__(self, initial=None):
        self.points = deepcopy(initial) if initial else {}

    def wrap(self, game, execute):
        async def dispatch(call, args):
            name = call['function']['name']
            if name not in TOOL_NAMES:
                return await execute(call, args)

            def success(result):
                return dict(tool=name, call_id=call['id'], status='succeeded', data=dict(result=deepcopy(result)))

            def failure(code, message):
                return dict(tool=name, call_id=call['id'], status='failed', error=dict(code=code, message=message))

            if name == 'list_pois':
                return success(dict(pois=self.points))
            key = args['name'].strip()
            if name == 'record_poi':
                if not key:
                    return failure('invalid_arguments', 'Give the POI a nonempty name.')
                if key in self.points:
                    return failure('poi_exists', 'This name already points to a saved location. Use list_pois or choose a new name.')
                here = await game.rpc('location')
                if not here['alive'] or not here['on_ground']:
                    return failure('unstable_position', 'Stand on the ground before recording a POI.')
                self.points[key] = dict(dimension=here['dimension'], position={
                    axis: floor(value) for axis, value in here['position'].items()})
                return success(dict(name=key, **self.points[key]))

            target = self.points.get(key)
            if target is None:
                return failure('unknown_poi', 'Use list_pois to look up the exact saved name.')
            here = await game.rpc('location')
            if here['dimension'] != target['dimension']:
                return failure('wrong_dimension', 'Travel to the recorded dimension before navigating to the POI.')
            forwarded = {**call, 'function': {**call['function'], 'name': 'navigate'}}
            result = await execute(forwarded, {**{k: v for k, v in args.items() if k != 'name'},
                                               'position': deepcopy(target['position'])})
            return {**result, 'tool': name, 'poi': dict(name=key, **deepcopy(target))}

        return dispatch
