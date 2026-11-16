"""Model-facing compass summary; raw observations retain every tracked entity."""
import math

ENTITY_OBSERVATION_VERSION = 'compass-entities-32-v2'
DIRECTIONS = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')


def summarize_entities(state):
    entities = state.get('nearby_entities')
    if not isinstance(entities, list) or 'position' not in state:
        return state
    scan = state.get('entity_scan', {})
    origin = scan.get('origin', state['position'])
    sectors = {direction: {} for direction in DIRECTIONS}
    candidates = []
    seen = {}
    for entity in entities:
        identity = entity.get('id')
        if identity is not None:
            if identity in seen and seen[identity] == entity: continue
            seen[identity] = entity
        position = entity['position']
        distance = math.dist([position[axis] for axis in ('x', 'y', 'z')],
                             [origin[axis] for axis in ('x', 'y', 'z')])
        if distance <= 32:
            candidates.append((distance, entity))
    for distance, entity in sorted(candidates, key=lambda pair: pair[0]):
        position = entity['position']
        dx, dz = position['x'] - origin['x'], position['z'] - origin['z']
        # World axes: N=-Z, E=+X. A shared horizontal cell uses N; height
        # remains explicit in the coordinates and the 3D distance.
        heading = math.degrees(math.atan2(dx, -dz)) if dx or dz else 0
        direction = DIRECTIONS[math.floor((heading + 22.5) / 45) % 8]
        group = sectors[direction].setdefault(entity['name'], {
            'type': entity.get('type', entity.get('category', 'unknown')),
            'count': 0, 'nearest': [],
        })
        group['count'] += 1
        if len(group['nearest']) < 2:
            group['nearest'].append({
                **{key: value for key, value in entity.items() if key not in ('name', 'type', 'category', 'pos', 'dist')},
                'dist': round(distance, 1),
            })
    result = {**{key: value for key, value in state.items() if key != 'entity_scan'},
            'nearby_entities': dict(radius=32, origin=origin, axes='N=-Z,E=+X', distance='3d', scope='client_tracked',
                                    count=len(candidates), sectors=sectors)}
    nearest = state.get('nearest_hostile')
    if isinstance(nearest, dict) and any(nearest == dict(id=item.get('id'), name=name, dist=item['dist'])
            for sector in sectors.values() for name, group in sector.items() for item in group['nearest']):
        result.pop('nearest_hostile')
    return result
