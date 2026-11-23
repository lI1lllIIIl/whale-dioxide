"""Practice diamond armor recipes, followed by deep mining starts."""
from pathlib import Path

from curriculum.armor import armor_course

ADVANCED = (
    ('full_set_crafting', dict(diamond=24, crafting_table=1)),
    ('craft_with_existing_piece', dict(diamond_chestplate=1, diamond=16, crafting_table=1)),
    ('finish_from_partial_diamonds', dict(iron_pickaxe=1, diamond=20, oak_log=8, crafting_table=1,
                                         water_bucket=1, torch=24, bread=8)),
    ('mine_and_craft', dict(iron_pickaxe=1, oak_log=8, crafting_table=1, water_bucket=1,
                           torch=24, bread=8)),
)


def create_course(checkpoint_manifest):
    return armor_course('diamond', ADVANCED, checkpoint_manifest, Path(__file__).with_name('prompt.txt'))
