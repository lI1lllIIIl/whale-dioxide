from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from curriculum import load_course
from harness.poi import PointsOfInterest


class Game:
    def __init__(self, point):
        self.move(point)

    def move(self, point):
        self.here = deepcopy(point)
        self.here.update(alive=True, on_ground=True)
        self.here['position']['x'] += .5
        self.here['position']['z'] += .5

    async def rpc(self, name):
        assert name == 'location'
        return self.here


def call(tool):
    return dict(id=tool, function=dict(name=tool))


class NavigationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.course = load_course('navigation', Path('.'))

    async def test_named_navigation_sends_full_xyz_and_refuses_other_dimension(self):
        world = self.course.plan('24-task')[2]
        points = PointsOfInterest(world['pois'])
        game = Game(world['start_point'])
        calls = []

        async def execute(request, args):
            calls.append((request['function']['name'], args))
            return dict(status='succeeded')

        task = points.wrap(game, execute)
        thinking = points.wrap(game, execute)
        result = await thinking(call('list_pois'), {})
        self.assertEqual(result['data']['result']['pois']['mine'], world['target'])
        result = await task(call('navigate_to_poi'), dict(name='mine'))
        self.assertEqual(result['tool'], 'navigate_to_poi')
        self.assertEqual(calls, [('navigate', dict(position=world['target']['position']))])
        game.here['dimension'] = 'the_nether'
        result = await task(call('navigate_to_poi'), dict(name='mine'))
        self.assertEqual(result['error']['code'], 'wrong_dimension')
        self.assertEqual(len(calls), 1)

    async def test_same_xz_on_surface_is_not_underground_arrival(self):
        world = self.course.plan('24-task')[2]
        points = PointsOfInterest(world['pois'])
        game = Game(world['start_point'])
        objective = self.course.objective(world, points)
        self.assertFalse((await objective(game, None))['complete'])
        game.move(world['target'])
        self.assertTrue((await objective(game, 0))['complete'])

    async def test_underground_bookmark_requires_surface_visit_before_return(self):
        world = self.course.plan('24-task')[3]
        points = PointsOfInterest(world['pois'])
        game = Game(world['start_point'])
        objective = self.course.objective(world, points)
        self.assertFalse((await objective(game, None))['recorded'])
        tool = points.wrap(game, None)
        await tool(call('record_poi'), dict(name='mine'))
        status = await objective(game, 0)
        self.assertTrue(status['recorded'])
        self.assertFalse(status['complete'])
        game.move(world['pois']['overlook'])
        self.assertFalse((await objective(game, 1))['left'])
        game.move(world['pois']['entrance'])
        self.assertTrue((await objective(game, 2))['left'])
        game.move(world['target'])
        self.assertTrue((await objective(game, 3))['complete'])

    async def test_late_surface_trip_requires_a_second_recorded_poi(self):
        world = self.course.plan('24-task')[0]
        points = PointsOfInterest(world['pois'])
        game = Game(world['start_point'])
        objective = self.course.objective(world, points)
        task = points.wrap(game, None)
        await objective(game, None)
        await task(call('record_poi'), dict(name='home'))
        game.move(world['pois']['outpost'])
        self.assertFalse((await objective(game, 1))['left'])
        await task(call('record_poi'), dict(name='camp'))
        self.assertTrue((await objective(game, 2))['left'])
        game.move(world['target'])
        self.assertTrue((await objective(game, 3))['complete'])
        self.assertEqual(set(points.points), {'outpost', 'home', 'camp'})

    async def test_rewards_are_paid_only_on_first_verified_progress(self):
        timeline = [(False, False, False), (True, False, False), (True, False, False),
                    (True, True, False), (True, True, True), (True, True, True)]
        with TemporaryDirectory() as folder:
            world = Path(folder)
            events = [dict(type='rollout_objective',
                           data=dict(turn=turn or None, recorded=recorded, left=left, complete=complete))
                      for turn, (recorded, left, complete) in enumerate(timeline)]
            (world / 'events.jsonl').write_text('\n'.join(map(json.dumps, events)))
            steps = [dict(harness_turn=turn, decision_id=f'step-{turn}',
                          transition=dict(reward=.005, components=dict(successful_tool=.005)))
                     for turn in range(1, len(timeline))]
            episode = dict(steps=steps)
            self.course.reward(world, [episode], 'task', None)
            evidence = json.loads((world / 'navigation-reward.json').read_text())
            self.assertEqual([(row['turn'], row['reward']) for row in evidence], [(1, .25), (3, .25), (4, 1.)])
            self.assertEqual([s['transition']['reward'] for s in steps], [.005] * len(steps))

    async def test_waits_for_landing_on_the_last_stair(self):
        world = self.course.plan('24-task')[3]
        points = PointsOfInterest(world['pois'])
        game = Game(world['start_point'])
        objective = self.course.objective(world, points)
        await objective(game, None)
        await points.wrap(game, None)(call('record_poi'), dict(name='mine'))
        game.move(world['pois']['entrance'])
        landed = game.here
        snapshots = iter([{**landed, 'on_ground': False}, landed])

        async def location(_name):
            return next(snapshots)

        game.rpc = location
        self.assertTrue((await objective(game, 1))['left'])
