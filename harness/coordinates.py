"""Observation-bound coordinate primitives for the three-mode model interface."""
from collections.abc import Mapping
from dataclasses import dataclass
import math


COORDINATE_VERSION = 'role-world-local-xyz-v4'
AXES = ('x', 'y', 'z')


def coordinate_contract():
    """The model coordinate contract included in three-mode interface identities."""
    return dict(version=COORDINATE_VERSION, origin='floor(observation.position)',
                role_coordinates=dict(thinking='world', task='observation-local', interrupt='observation-local'),
                task_global_position='state.global_position: absolute reported xyz in state.dimension; orientation only',
                axes=dict(x='east', y='up', z='south'),
                block_positions='integer xyz', point_positions='finite numeric xyz',
                map_cell='(column-radius, dy, row-radius)',
                action_frame='decision observation; resolve before dispatch',
                internal_positions='absolute xyz with dimension',
                foreign_positions='dimension and opaque position reference',
                handoff_payload='Thinking to Task: strict JSON contract; target_position is world xz/xyz or explicit null; dimension required',
                horizontal_targets='omitted y stays unspecified; position conditions use horizontal distance')


def _coordinates(position, *, block, horizontal=False):
    axes = ('x', 'z') if horizontal and isinstance(position, Mapping) and set(position) == {'x', 'z'} else AXES
    if not isinstance(position, Mapping) or set(position) != set(axes):
        raise ValueError('Position must contain exactly x, y and z' + (' or x and z' if horizontal else ''))
    values = tuple(position[axis] for axis in axes)
    if block:
        if any(type(value) is not int for value in values):
            raise ValueError('Block coordinates must be integers')
    elif any(not (type(value) is int or type(value) is float and math.isfinite(value))
             for value in values):
        raise ValueError('Point coordinates must be finite numbers')
    return values


@dataclass(frozen=True)
class CoordinateFrame:
    """An immutable origin and dimension captured from one raw observation.

    These methods translate positions only. IDs, distances, displacement vectors
    and directions do not change. The caller resolves tool targets using the
    decision's frame before awaiting execution, and keeps the absolute targets
    and dimension internally. No movement or map-bound checks happen here.
    """
    origin: tuple[int, int, int]
    dimension: str

    def __post_init__(self):
        if (not isinstance(self.origin, tuple) or len(self.origin) != 3
                or any(type(value) is not int for value in self.origin)):
            raise ValueError('Frame origin must be an immutable integer xyz tuple')
        if not isinstance(self.dimension, str) or not self.dimension.strip():
            raise ValueError('Frame requires the observation dimension')

    @classmethod
    def from_observation(cls, observation):
        """Use reported position, including its precision; never a live re-read."""
        if not isinstance(observation, Mapping):
            raise ValueError('Frame requires an observation')
        position = _coordinates(observation.get('position'), block=False)
        origin = tuple(math.floor(value) for value in position)
        if 'local_map' in observation:
            local_map = observation['local_map']
            reported = local_map.get('origin') if isinstance(local_map, Mapping) else None
            if (not isinstance(reported, (list, tuple)) or len(reported) != 3
                    or any(type(value) is not int for value in reported) or tuple(reported) != origin):
                raise ValueError('Map origin differs from the observation coordinate frame')
        return cls(origin, observation.get('dimension'))

    def to_world(self, position, *, block=False, horizontal=False):
        """Resolve a local position against this frame, without rounding points."""
        _coordinates(position, block=block, horizontal=horizontal)
        return {axis: origin + position[axis] for axis, origin in zip(AXES, self.origin) if axis in position}

    def to_local(self, position, *, block=False, horizontal=False):
        """Project an absolute position in this frame's dimension into local xyz."""
        _coordinates(position, block=block, horizontal=horizontal)
        return {axis: position[axis] - origin for axis, origin in zip(AXES, self.origin) if axis in position}
