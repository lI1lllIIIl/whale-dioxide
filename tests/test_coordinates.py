"""Historical local-frame arithmetic only; current models use world xyz without it."""
from dataclasses import FrozenInstanceError
import unittest

from harness.coordinates import CoordinateFrame


class CoordinateFrameTests(unittest.TestCase):
    def test_negative_reported_position_is_floored_and_axes_do_not_rotate(self):
        observation = dict(position=dict(x=-.25, y=63.75, z=-1.25), dimension='overworld',
                           local_map=dict(origin=[-1, 63, -2]), yaw=0)
        frame = CoordinateFrame.from_observation(observation)
        self.assertEqual(frame.origin, (-1, 63, -2))
        self.assertEqual(frame.to_world(dict(x=1, y=1, z=-1), block=True), dict(x=0, y=64, z=-3))
        observation['yaw'] = 3.14
        self.assertEqual(CoordinateFrame.from_observation(observation), frame)

    def test_rollout_map_cell_resolves_to_the_observed_wood_position(self):
        frame = CoordinateFrame.from_observation(dict(
            position=dict(x=25.6, y=87, z=9.6), dimension='overworld',
            local_map=dict(origin=[25, 87, 9])))
        # The rollout's row 0, column 2, dy=-1, radius=4.
        local = dict(x=-2, y=-1, z=-4)
        world = frame.to_world(local, block=True)
        self.assertEqual(world, dict(x=23, y=86, z=5))
        self.assertEqual(frame.to_local(world, block=True), local)

    def test_entity_points_keep_fractional_precision_and_round_trip(self):
        frame = CoordinateFrame((-1, 63, -2), 'overworld')
        world = dict(x=-.125, y=64.75, z=-2.625)
        local = frame.to_local(world)
        self.assertEqual(local, dict(x=.875, y=1.75, z=-.625))
        self.assertEqual(frame.to_world(local), world)

    def test_captured_frame_and_resolved_target_survive_movement_and_dimension_change(self):
        observation = dict(position=dict(x=24.5, y=88, z=7.5), dimension='overworld',
                           local_map=dict(origin=[24, 88, 7]))
        decision_frame = CoordinateFrame.from_observation(observation)
        target = dict(x=3, y=0, z=-2)
        resolved = decision_frame.to_world(target, block=True)
        observation['position']['x'] = 26.5
        observation['local_map']['origin'][0] = 26
        current_frame = CoordinateFrame.from_observation(observation)
        self.assertEqual(current_frame.to_local(resolved, block=True), dict(x=1, y=0, z=-2))
        observation['dimension'] = 'the_nether'
        self.assertEqual(decision_frame.dimension, 'overworld')
        self.assertEqual(decision_frame.origin, (24, 88, 7))
        self.assertEqual(resolved, dict(x=27, y=88, z=5))
        self.assertEqual(decision_frame.to_world(target, block=True), resolved)
        with self.assertRaises(FrozenInstanceError):
            decision_frame.origin = current_frame.origin

    def test_rejects_invalid_points_and_fractional_block_positions(self):
        frame = CoordinateFrame((0, 64, 0), 'overworld')
        for method in (frame.to_world, frame.to_local):
            for value in (True, '1', float('nan'), float('inf'), -float('inf')):
                with self.subTest(method=method.__name__, value=value), self.assertRaises(ValueError):
                    method(dict(x=value, y=0, z=0))
            with self.assertRaises(ValueError):
                method(dict(x=.5, y=0, z=0), block=True)
            with self.assertRaises(ValueError):
                method(dict(x=1, z=0))

    def test_rejects_a_mismatched_map_origin_or_missing_dimension(self):
        with self.assertRaisesRegex(ValueError, 'Map origin'):
            CoordinateFrame.from_observation(dict(position=dict(x=-.1, y=64, z=0),
                dimension='overworld', local_map=dict(origin=[0, 64, 0])))
        with self.assertRaisesRegex(ValueError, 'dimension'):
            CoordinateFrame.from_observation(dict(position=dict(x=0, y=64, z=0)))
