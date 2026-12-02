"""Fast read-only 16x16x16 section cache backed by mc-agent-api v1.3.27 POST /get_section.

Strictly respects anti-X-ray semantics:
- Exposed air/transparent blocks and any solid block touching air/transparent return real block names.
- 6-face buried solid blocks return ``"occluded"``, which means confirmed solid non-air non-liquid rock.
- Never attempts to infer hidden ores; uses ``/get_section`` only to replace hundreds of slow
  sequential ``/get_block`` round-trips for dry-rock cover selection, shoreline bank checks, and
  underground aquifer escape.
"""
from __future__ import annotations

import math
import time

from .runner import HarnessError, TransportError

AIR_NAMES = frozenset(('air', 'cave_air', 'void_air'))
LIQUID_NAMES = frozenset(('water', 'lava', 'flowing_water', 'flowing_lava'))
NON_SOLID_LANDING = AIR_NAMES | LIQUID_NAMES | frozenset((
    'short_grass', 'tall_grass', 'fern', 'large_fern', 'dead_bush', 'snow',
    'torch', 'wall_torch', 'soul_torch', 'redstone_torch', 'fire', 'soul_fire',
    'vine', 'glow_lichen', 'seagrass', 'tall_seagrass', 'kelp', 'kelp_plant',
    'pointed_dripstone', 'sculk_vein', 'moss_carpet', 'hanging_roots', 'cobweb',
    'rail', 'powered_rail', 'detector_rail', 'activator_rail', 'lily_pad',
    'sugar_cane', 'bamboo', 'cactus', 'unknown',
))
STONE_SOURCES = frozenset(('stone', 'cobblestone', 'deepslate', 'cobbled_deepslate'))
TRANSIENT_SECTION_ERRORS = frozenset((
    'not_loaded', 'out_of_range', 'rate_limited', 'timeout', 'busy',
))


def decode_section(payload: dict) -> list[str] | None:
    """Decode a ``POST /get_section`` response into a 4096-element yzx block-name list."""
    if not isinstance(payload, dict):
        return None
    palette_raw = payload.get('palette')
    data = payload.get('data')
    if not isinstance(palette_raw, list) or not isinstance(data, list):
        return None
    palette = [str(name).removeprefix('minecraft:') for name in palette_raw]
    encoding = str(payload.get('encoding') or 'rle').lower()
    blocks: list[str] = []
    if encoding == 'flat':
        for idx in data:
            if not isinstance(idx, int) or idx < 0 or idx >= len(palette):
                return None
            blocks.append(palette[idx])
    else:
        for pair in data:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return None
            idx, run = pair
            if not isinstance(idx, int) or not isinstance(run, int) or run < 0 or idx < 0 or idx >= len(palette):
                return None
            blocks.extend([palette[idx]] * run)
    if len(blocks) != 4096:
        return None
    order = str(payload.get('order') or 'yzx').lower()
    if order == 'yzx':
        return blocks
    # Reorder non-yzx encodings into canonical yzx: (dy << 8) | (dz << 4) | dx
    reordered = ['unknown'] * 4096
    for i, name in enumerate(blocks):
        if order == 'xyz':
            dx, dy, dz = (i >> 8) & 15, (i >> 4) & 15, i & 15
        elif order == 'xzy':
            dx, dz, dy = (i >> 8) & 15, (i >> 4) & 15, i & 15
        else:
            return None
        reordered[(dy << 8) | (dz << 4) | dx] = name
    return reordered


class SectionCache:
    """Per-executor TTL cache over ``POST /get_section`` with graceful fallback on older servers/mocks."""

    def __init__(self, game, *, ttl: float = 3.0):
        self.game = game
        self.ttl = float(ttl)
        self._cache: dict[tuple[int, int, int], tuple[float, list[str]]] = {}
        self._unsupported = False

    def clear(self) -> None:
        self._cache.clear()

    def invalidate(self, x: int, y: int, z: int) -> None:
        """Invalidate the section containing (x, y, z) and any adjacent section touched on a boundary."""
        xi, yi, zi = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        cx, cy, cz = xi >> 4, yi >> 4, zi >> 4
        self._cache.pop((cx, cy, cz), None)
        lx, ly, lz = xi & 15, yi & 15, zi & 15
        if lx == 0:
            self._cache.pop((cx - 1, cy, cz), None)
        elif lx == 15:
            self._cache.pop((cx + 1, cy, cz), None)
        if ly == 0:
            self._cache.pop((cx, cy - 1, cz), None)
        elif ly == 15:
            self._cache.pop((cx, cy + 1, cz), None)
        if lz == 0:
            self._cache.pop((cx, cy, cz - 1), None)
        elif lz == 15:
            self._cache.pop((cx, cy, cz + 1), None)

    async def get_section(self, cx: int, cy: int, cz: int) -> list[str] | None:
        if self._unsupported or self.game is None or not hasattr(self.game, '_post'):
            return None
        key = (int(cx), int(cy), int(cz))
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and (now - cached[0]) <= self.ttl:
            return cached[1]
        try:
            payload = await self.game._post(
                '/get_section', cx=key[0], cy=key[1], cz=key[2], encoding='rle',
            )
        except TransportError:
            return None
        except HarnessError as err:
            if err.code not in TRANSIENT_SECTION_ERRORS:
                self._unsupported = True
            return None
        except Exception:
            self._unsupported = True
            return None
        blocks = decode_section(payload)
        if blocks is None:
            self._unsupported = True
            return None
        self._cache[key] = (now, blocks)
        return blocks

    def _cached_block(self, x: int, y: int, z: int) -> str | None:
        key = (x >> 4, y >> 4, z >> 4)
        entry = self._cache.get(key)
        if entry is None:
            return None
        idx = ((y & 15) << 8) | ((z & 15) << 4) | (x & 15)
        return entry[1][idx]

    async def block_at(self, x: int, y: int, z: int) -> str | None:
        xi, yi, zi = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        blocks = await self.get_section(xi >> 4, yi >> 4, zi >> 4)
        if blocks is None:
            return None
        return blocks[((yi & 15) << 8) | ((zi & 15) << 4) | (xi & 15)]

    async def prefetch_box(
        self, x0: int, y0: int, z0: int, x1: int, y1: int, z1: int, *, max_sections: int = 8,
    ) -> bool:
        if self._unsupported or self.game is None or not hasattr(self.game, '_post'):
            return False
        mid_cx = ((x0 + x1) // 2) >> 4
        mid_cy = ((y0 + y1) // 2) >> 4
        mid_cz = ((z0 + z1) // 2) >> 4
        keys = [
            (cx, cy, cz)
            for cx in range(x0 >> 4, (x1 >> 4) + 1)
            for cy in range(y0 >> 4, (y1 >> 4) + 1)
            for cz in range(z0 >> 4, (z1 >> 4) + 1)
        ]
        keys.sort(key=lambda k: (abs(k[0] - mid_cx) + abs(k[1] - mid_cy) + abs(k[2] - mid_cz), k))
        loaded = 0
        for cx, cy, cz in keys[:max_sections]:
            if await self.get_section(cx, cy, cz) is not None:
                loaded += 1
            elif self._unsupported:
                return False
        return loaded > 0

    async def find_safe_cover_targets(
        self,
        px: int,
        py: int,
        pz: int,
        diggable: set[str] | frozenset[str],
        *,
        stone_only: bool = False,
        radius: int = 6,
        max_results: int = 32,
    ) -> list[tuple[int, int, int, str, bool]] | None:
        """Return exposed, liquid-free diggable cover blocks near (px, py, pz), or None if unavailable."""
        ok = await self.prefetch_box(
            px - radius - 1, py - 2, pz - radius - 1,
            px + radius + 1, py + 3, pz + radius + 1,
            max_sections=8,
        )
        if not ok:
            return None
        out: list[tuple[int, int, int, int, int, str, bool]] = []
        for by in range(py - 1, py + 3):
            for bx in range(px - radius, px + radius + 1):
                for bz in range(pz - radius, pz + radius + 1):
                    if (bx, by, bz) == (px, py - 1, pz):
                        continue
                    name = self._cached_block(bx, by, bz)
                    if not name or name == 'occluded' or name not in diggable:
                        continue
                    if stone_only and name not in STONE_SOURCES:
                        continue
                    safe = True
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        nb = self._cached_block(bx + dx, by + dy, bz + dz)
                        if nb is None or nb in LIQUID_NAMES:
                            safe = False
                            break
                    if not safe:
                        continue
                    dist = abs(bx - px) + abs(by - py) + abs(bz - pz)
                    is_adj = (max(abs(bx - px), abs(bz - pz)) <= 2 and -1 <= (by - py) <= 2)
                    out.append((0 if is_adj else 1, dist, abs(by - py), bx, by, bz, name, is_adj))
        out.sort(key=lambda item: (item[0], item[1], item[2]))
        return [(bx, by, bz, name, is_adj) for _, _, _, bx, by, bz, name, is_adj in out[:max_results]]

    async def find_dry_rock_landing(
        self,
        px: int,
        py: int,
        pz: int,
        *,
        radius: int = 12,
        min_y_offset: int = -4,
        max_y_offset: int = 6,
        max_results: int = 10,
    ) -> list[tuple[int, int, int]] | None:
        """Find dry walkable standing cells surrounded by solid rock (zero adjacent water/lava)."""
        ok = await self.prefetch_box(
            px - radius - 2, py + min_y_offset - 2, pz - radius - 2,
            px + radius + 2, py + max_y_offset + 2, pz + radius + 2,
            max_sections=8,
        )
        if not ok:
            return None
        scored: list[tuple[float, tuple[int, int, int]]] = []
        for y in range(py + min_y_offset, py + max_y_offset + 1):
            for x in range(px - radius, px + radius + 1):
                for z in range(pz - radius, pz + radius + 1):
                    hdist = math.hypot(x - px, z - pz)
                    if hdist < 3.0 or hdist > radius + 0.5:
                        continue
                    feet = self._cached_block(x, y, z)
                    head = self._cached_block(x, y + 1, z)
                    floor = self._cached_block(x, y - 1, z)
                    if feet not in AIR_NAMES or head not in AIR_NAMES:
                        continue
                    if not floor or floor in NON_SOLID_LANDING:
                        continue
                    # Require zero water/lava in 3x3x3 envelope around feet and directly beneath floor.
                    liquid_near = False
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                nb = self._cached_block(x + dx, y + dy, z + dz)
                                if nb is None or nb in LIQUID_NAMES:
                                    liquid_near = True
                                    break
                            if liquid_near:
                                break
                        if liquid_near:
                            break
                    if liquid_near:
                        continue
                    sub_floor = self._cached_block(x, y - 2, z)
                    if sub_floor in LIQUID_NAMES:
                        continue
                    # Prefer solid staircase foundation below and nearby solid walls, closer distance.
                    solid_below_bonus = -3.0 if (sub_floor and sub_floor not in NON_SOLID_LANDING) else 0.0
                    dry_wall_count = sum(
                        1 for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if (self._cached_block(x + dx, y - 1, z + dz) or 'unknown') not in NON_SOLID_LANDING
                    )
                    score = hdist + abs(y - py) * 0.6 + solid_below_bonus - dry_wall_count * 0.5
                    scored.append((score, (x, y, z)))
        scored.sort(key=lambda item: item[0])
        picked: list[tuple[int, int, int]] = []
        for _, cand in scored:
            if all(abs(cand[0] - p[0]) + abs(cand[1] - p[1]) + abs(cand[2] - p[2]) >= 3 for p in picked):
                picked.append(cand)
                if len(picked) >= max_results:
                    break
        return picked

    async def find_dry_bank_beside(self, wx: int, wy: int, wz: int, cur_pos: dict) -> dict | None:
        """Fast cached shoreline lookup for _find_dry_bank_beside; returns None if unavailable or none found."""
        ok = await self.prefetch_box(wx - 2, wy, wz - 2, wx + 2, wy + 3, wz + 2, max_sections=4)
        if not ok:
            return None
        air_like = AIR_NAMES | frozenset(('short_grass', 'snow'))
        banks: list[tuple[float, dict]] = []
        cx = float(cur_pos.get('x', wx))
        cy = float(cur_pos.get('y', wy))
        cz = float(cur_pos.get('z', wz))
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
            for dy in (0, 1):
                fx, fy, fz = wx + dx, wy + dy, wz + dz
                fname = self._cached_block(fx, fy, fz)
                if not fname or fname in NON_SOLID_LANDING:
                    continue
                aname = self._cached_block(fx, fy + 1, fz)
                if aname not in air_like:
                    continue
                hname = self._cached_block(fx, fy + 2, fz)
                if hname in LIQUID_NAMES:
                    continue
                stand = {'x': fx, 'y': fy + 1, 'z': fz}
                dist = math.sqrt((cx - fx) ** 2 + (cy - (fy + 1)) ** 2 + (cz - fz) ** 2)
                banks.append((dist, stand))
        if not banks:
            return None
        banks.sort(key=lambda item: item[0])
        return banks[0][1]
