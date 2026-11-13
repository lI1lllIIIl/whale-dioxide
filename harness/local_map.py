"""Local-map settings, character mapping and observation-format identity."""

LOCAL_MAP_VERSION = 'local-map-chars-v1'
SOIL = {'dirt', 'grass_block', 'coarse_dirt', 'rooted_dirt', 'podzol', 'mycelium',
        'mud', 'clay', 'farmland', 'dirt_path'}
STONE = {'stone', 'deepslate', 'cobblestone', 'cobbled_deepslate', 'granite', 'diorite', 'andesite',
         'tuff', 'calcite', 'netherrack', 'blackstone', 'basalt', 'smooth_basalt', 'end_stone'}


def character(name):
    if name.endswith('_ore') or name == 'ancient_debris': return '矿'
    if name in ('air', 'cave_air', 'void_air'): return '.'
    if name in SOIL: return '土'
    if name.endswith(('_log', '_wood', '_planks', '_stem', '_hyphae')): return '木'
    if name in STONE: return '石'
    if name.endswith('_leaves'): return '叶'
    return {'water': '水', 'lava': '熔', 'fire': '火', 'soul_fire': '火'}.get(name, '?')


def without_local_map(value):
    """Handoffs retain evidence; the next automatic observation supplies the map."""
    if isinstance(value, dict):
        return {key: without_local_map(item) for key, item in value.items() if key != 'local_map'}
    if isinstance(value, list):
        return [without_local_map(item) for item in value]
    return value


def settings(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value) - {'radius', 'y_offsets'}:
        raise ValueError('local_map accepts radius and y_offsets')
    radius = value.get('radius', 4)
    offsets = value.get('y_offsets', [-1, 0, 1])
    if type(radius) is not int or radius < 0:
        raise ValueError('local_map.radius must be a nonnegative integer')
    if not isinstance(offsets, list) or any(type(dy) is not int for dy in offsets):
        raise ValueError('local_map.y_offsets must be an array of integers')
    return dict(radius=radius, y_offsets=list(offsets))
