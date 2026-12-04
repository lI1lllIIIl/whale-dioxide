"""Persistent surface exploration engine (OS-WAC heading lock + grid sector memory).

Combines:
- OpenSky Winding & Spawn-Anchored Compass (locked heading, right-hand wall-follow,
  360-degree enclosure detection, isolated-island swim breakout), and
- Grid sector visited/failed tracking so multi-call exploration never oscillates
  around spawn in deserts, basins, treeless plains, or steep barren peaks.
"""
from __future__ import annotations

import math


COMPASS_8: tuple[tuple[str, int, int], ...] = (
    ('N', 0, -1),
    ('NE', 1, -1),
    ('E', 1, 0),
    ('SE', 1, 1),
    ('S', 0, 1),
    ('SW', -1, 1),
    ('W', -1, 0),
    ('NW', -1, -1),
)

ALL_WOOD_BLOCKS: tuple[str, ...] = (
    'oak_log', 'spruce_log', 'birch_log', 'jungle_log',
    'acacia_log', 'dark_oak_log', 'mangrove_log', 'cherry_log',
    'stripped_oak_log', 'stripped_spruce_log', 'stripped_birch_log', 'stripped_jungle_log',
    'stripped_acacia_log', 'stripped_dark_oak_log', 'stripped_mangrove_log', 'stripped_cherry_log',
    'oak_wood', 'spruce_wood', 'birch_wood', 'jungle_wood',
    'acacia_wood', 'dark_oak_wood', 'mangrove_wood', 'cherry_wood',
)

VILLAGE_PLANK_BLOCKS: tuple[str, ...] = (
    'oak_planks', 'spruce_planks', 'birch_planks', 'acacia_planks',
    'dark_oak_planks', 'jungle_planks', 'mangrove_planks', 'cherry_planks',
)

FOREST_BEACON_BLOCKS: tuple[str, ...] = (
    'oak_leaves', 'spruce_leaves', 'birch_leaves', 'dark_oak_leaves',
    'acacia_leaves', 'jungle_leaves', 'mangrove_leaves', 'cherry_leaves',
)

LOWLAND_TERRAIN_BLOCKS: tuple[str, ...] = ('grass_block', 'dirt')


def _cardinal_from_idx(idx: int) -> str:
    """Map an 8-direction index to the nearest cardinal direction for staircase digging."""
    name = COMPASS_8[idx % 8][0]
    if name in ('N', 'NE'):
        return 'north'
    if name in ('E', 'SE'):
        return 'east'
    if name in ('S', 'SW'):
        return 'south'
    return 'west'


class SurfaceExplorer:
    """Episode-persistent directional surface explorer for wood & water discovery."""

    def __init__(self, *, cell_size: int = 24, initial_heading: int = 0):
        self.cell_size = max(8, int(cell_size))
        self.locked_idx = int(initial_heading) % 8
        self.visited_sectors: set[tuple[int, int]] = set()
        self.failed_sectors: set[tuple[int, int]] = set()
        self.accumulated_turn: int = 0
        self.stuck_streak: int = 0
        self.force_swim_out: bool = False
        self.water_blocked_streak: int = 0
        self.trap_anchor: tuple[float, float] | None = None

    def sector_of(self, x: float, z: float) -> tuple[int, int]:
        return (math.floor(float(x) / self.cell_size), math.floor(float(z) / self.cell_size))

    def mark_visited(self, x: float, z: float) -> None:
        self.visited_sectors.add(self.sector_of(x, z))
        if self.trap_anchor is not None:
            if math.hypot(float(x) - self.trap_anchor[0], float(z) - self.trap_anchor[1]) > 20.0:
                self.trap_anchor = None
                self.accumulated_turn = 0
                self.force_swim_out = False
                self.water_blocked_streak = 0

    def lock_toward(self, cur_x: float, cur_z: float, target_x: float, target_z: float) -> int:
        """Align locked_idx toward a spotted beacon (tree/leaves/water)."""
        dx = float(target_x) - float(cur_x)
        dz = float(target_z) - float(cur_z)
        if abs(dx) < 1e-3 and abs(dz) < 1e-3:
            return self.locked_idx
        angle = math.atan2(dx, -dz)
        self.locked_idx = round(angle / (math.pi / 4.0)) % 8
        return self.locked_idx

    def propose_waypoint(self, x: float, z: float, *, step: int = 18) -> dict:
        """Propose next waypoint: continue locked_idx if unvisited, else OS-WAC right-hand shift."""
        self.mark_visited(x, z)
        # OS-WAC priority: continue locked heading, then right-hand wall-follow (+45, +90, -45, +135, -90, +180, -135)
        shift_order = (0, 1, 2, -1, 3, -2, 4, -3)
        chosen = None
        for pass_idx in (0, 1):
            for shift in shift_order:
                idx = (self.locked_idx + shift) % 8
                name, ux, uz = COMPASS_8[idx]
                norm = math.hypot(ux, uz) or 1.0
                tx = int(round(float(x) + (ux / norm) * step))
                tz = int(round(float(z) + (uz / norm) * step))
                sec = self.sector_of(tx, tz)
                if pass_idx == 0 and (sec in self.visited_sectors or sec in self.failed_sectors):
                    continue
                if pass_idx == 1 and sec in self.failed_sectors:
                    continue
                chosen = (idx, shift, name, tx, tz, sec)
                break
            if chosen is not None:
                break

        if chosen is None:
            # All surrounding sectors failed; clear failed set and force a right-hand turn
            self.failed_sectors.clear()
            idx = (self.locked_idx + 2) % 8
            shift = 2
            name, ux, uz = COMPASS_8[idx]
            norm = math.hypot(ux, uz) or 1.0
            tx = int(round(float(x) + (ux / norm) * step))
            tz = int(round(float(z) + (uz / norm) * step))
            sec = self.sector_of(tx, tz)
            chosen = (idx, shift, name, tx, tz, sec)

        idx, shift, name, tx, tz, sec = chosen
        if shift != 0:
            self.accumulated_turn += abs(shift) * 45
            if self.trap_anchor is None:
                self.trap_anchor = (float(x), float(z))
        self.locked_idx = idx
        return {
            'dir_idx': idx,
            'dir_name': name,
            'cardinal': _cardinal_from_idx(idx),
            'x': tx,
            'z': tz,
            'sector': sec,
            'force_swim_out': self.force_swim_out,
        }

    def record_move(
        self,
        start_x: float,
        start_z: float,
        end_x: float,
        end_z: float,
        waypoint: dict,
        *,
        in_water: bool = False,
        water_blocked: bool = False,
    ) -> bool:
        """Record actual displacement; rotate right on stall and detect 360-degree traps."""
        moved = math.hypot(float(end_x) - float(start_x), float(end_z) - float(start_z))
        self.mark_visited(end_x, end_z)
        if moved >= 3.0:
            self.stuck_streak = 0
            if not in_water and not water_blocked:
                self.water_blocked_streak = 0
            return True

        self.stuck_streak += 1
        if in_water or water_blocked:
            self.water_blocked_streak += 1
        if self.trap_anchor is None:
            self.trap_anchor = (float(start_x), float(start_z))
        self.failed_sectors.add(waypoint['sector'])
        # OS-WAC right-hand obstacle turn (+90 degrees)
        self.locked_idx = (waypoint['dir_idx'] + 2) % 8
        self.accumulated_turn += 90
        return False

    def classify_trap(self, y: float, *, in_water: bool = False, water_nearby: bool = False) -> str | None:
        """Classify enclosure trap once 360-degree loop or repeated stall is detected."""
        # Wave-39E: On a dry island surrounded by deep water (in_water=False!), 2 water-blocked stalls trigger island_swim!
        if (self.water_blocked_streak >= 2 or (water_nearby and self.stuck_streak >= 2)) and float(y) < 85.0:
            self.force_swim_out = True
            self.accumulated_turn = 0
            return 'island_swim'
        if self.accumulated_turn < 360 and self.stuck_streak < 3:
            return None
        if in_water or self.water_blocked_streak >= 2 or water_nearby:
            self.force_swim_out = True
            self.accumulated_turn = 0
            return 'island_swim'
        if float(y) >= 85.0:
            self.accumulated_turn = 0
            return 'high_peak_descend'
        self.accumulated_turn = 0
        return 'basin_climb_out'

    def current_cardinal(self) -> str:
        return _cardinal_from_idx(self.locked_idx)

