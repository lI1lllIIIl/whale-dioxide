"""Training and deployment action scopes for fixed V3 survival-and-food observations."""
from functools import lru_cache

SCHEMA='frame_block_mask_v1'
NO_BLOCKS='block_none_v1'
CONDITIONAL='block_place_survive_creeper10_v1'
SCOPES=(NO_BLOCKS,CONDITIONAL)


def stamp(scope):
    if scope is None:
        return {}
    if scope not in SCOPES:
        raise ValueError(f'Unknown native action scope {scope}')
    return dict(action_scope=scope,action_scope_schema=SCHEMA)


def stored_scope(saved):
    scope=saved.get('action_scope')
    if set(stamp(scope).items())!={(key,saved[key]) for key in ('action_scope','action_scope_schema') if key in saved}:
        raise ValueError('Checkpoint action scope/version mismatch')
    return scope


@lru_cache(maxsize=1)
def placement_bits():
    from .policy import FIRST_BLOCK,HANDOFF_ACTIONS
    return sum(1 << (i-FIRST_BLOCK) for i,token in enumerate(HANDOFF_ACTIONS) if token.startswith('<放'))


def placement_allowed(observation,scope):
    if scope==NO_BLOCKS:
        return False
    if scope!=CONDITIONAL:
        raise ValueError(f'Unknown restricted action scope {scope}')
    return observation['survival_food']['objective']=='survive' or any(
        mob['name']=='creeper' and mob.get('health',0)>0 and mob['dist']<=10
        for mob in observation['nearby_entities'])


def allows_label(action,observation,scope):
    if scope is None:
        return True
    return not action.startswith('<挖') and (not action.startswith('<放') or placement_allowed(observation,scope))


def project(observation,physical_mask,scope):
    if scope is None:
        return physical_mask
    from .policy import mask_words
    other,blocks=mask_words(physical_mask)
    return [other,blocks & placement_bits() if placement_allowed(observation,scope) else 0]
