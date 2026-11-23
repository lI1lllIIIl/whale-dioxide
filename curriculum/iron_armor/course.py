"""Practice iron armor recipes, smelting and resource acquisition."""
from pathlib import Path

from curriculum.armor import armor_course

ADVANCED = (
    ('full_set_crafting', dict(iron_ingot=24, crafting_table=1)),
    ('smelt_and_craft', dict(raw_iron=24, coal=3, furnace=1, crafting_table=1)),
    ('finish_from_partial_iron', dict(iron_pickaxe=1, iron_ingot=16, coal=4, furnace=1,
                                    crafting_table=1, torch=16, bread=6)),
    ('mine_smelt_and_craft', dict(stone_pickaxe=1, oak_log=8, coal=4, furnace=1, crafting_table=1,
                                 torch=16, bread=6)),
)


def create_course(checkpoint_manifest):
    return armor_course('iron', ADVANCED, checkpoint_manifest, Path(__file__).with_name('prompt.txt'))
