"""Step 3.4: random rivers, lakes, forests and trees for generated battles."""

import io
import random
import zipfile
from collections import deque

import pytest

from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import Scenario, UnitSpec
from openra_agent.battle.terrain import (
    FOREST_RADIUS,
    TREE_FOOTPRINTS,
    Terrain,
    TerrainOptions,
    blocked_cells,
    footprint,
    generate_terrain,
)
from openra_agent.battle.validate import problems

WIDTH, HEIGHT = 36, 26
OWN, ENEMY = (6, 13), (29, 13)
CLEAR = [(x, y) for cx, cy in (OWN, ENEMY) for x in range(cx - 3, cx + 4) for y in range(cy - 3, cy + 4)]
EVERYTHING = TerrainOptions(rivers=(1, 1), lakes=(1, 3), forests=(1, 3), trees=(2, 6))
FOUR = ((1, 0), (-1, 0), (0, 1), (0, -1))


def terrain(seed: int, options: TerrainOptions, width: int = WIDTH, height: int = HEIGHT) -> Terrain:
    return generate_terrain(
        random.Random(seed), width, height, options, keep_clear=CLEAR, connect=[OWN, ENEMY]
    )


def battle(seed: int, made: Terrain) -> Scenario:
    return Scenario(
        f"t{seed}",
        WIDTH,
        HEIGHT,
        [UnitSpec("e1", *OWN)],
        [UnitSpec("e1", *ENEMY)],
        trees=made.trees,
        water=made.water,
    )


def blocked(made: Terrain) -> set:
    return set(made.water) | {cell for tree in made.trees for cell in blocked_cells(tree)}


def regions(cells: set, steps=FOUR) -> list[set]:
    """the groups of cells that touch each other"""
    left, found = set(cells), []
    while left:
        start = left.pop()
        group, queue = {start}, deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in steps:
                cell = (x + dx, y + dy)
                if cell in left:
                    left.remove(cell)
                    group.add(cell)
                    queue.append(cell)
        found.append(group)
    return found


def playable(width: int = WIDTH, height: int = HEIGHT) -> set:
    return {(x, y) for x in range(1, width - 1) for y in range(1, height - 1)}


# ---- every generated map


def test_no_options_means_no_terrain():
    assert generate_terrain(random.Random(0), WIDTH, HEIGHT) == Terrain()
    assert terrain(0, TerrainOptions()) == Terrain((), ())


def test_the_same_seed_gives_the_same_terrain():
    assert terrain(7, EVERYTHING) == terrain(7, EVERYTHING)
    assert len({terrain(seed, EVERYTHING) for seed in range(10)}) == 10


@pytest.mark.parametrize("seed", range(200))
def test_generated_terrain_is_valid_clear_of_both_sides_and_keeps_a_path(seed):
    made = terrain(seed, EVERYTHING)
    assert made.trees and made.water
    assert problems(battle(seed, made)) == []
    covered = set(made.water) | {cell for tree in made.trees for cell in footprint(tree)}
    assert not covered & set(CLEAR)
    assert covered <= playable()
    land = playable() - blocked(made)
    assert any(OWN in group and ENEMY in group for group in regions(land))  # walking only up, down and across


def test_a_generated_battle_writes_to_an_oramap():
    made = terrain(3, EVERYTHING)
    with zipfile.ZipFile(io.BytesIO(write_oramap(battle(3, made)))) as archive:
        lines = archive.read("map.yaml").decode().splitlines()
    neutral = sum(line.startswith("\t\tOwner: Neutral") for line in lines)
    assert neutral == 2 + len(made.trees)  # the two spawns, then the trees


# ---- each feature


@pytest.mark.parametrize("seed", range(20))
def test_lakes_are_separate_blobs_of_the_chosen_size(seed):
    made = terrain(seed, TerrainOptions(lakes=(3, 3), lake_size=(5, 9)))
    lakes = regions(set(made.water))
    assert len(lakes) == 3 and all(5 <= len(lake) <= 9 for lake in lakes)
    assert len(made.water) == len(set(made.water)) and made.trees == ()


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("crossings", [1, 2])
def test_a_river_crosses_the_map_and_only_its_gaps_get_across(seed, crossings):
    options = TerrainOptions(
        rivers=(1, 1), river_width=(1, 2), crossings=(crossings, crossings), crossing_width=(3, 3)
    )
    water = set(terrain(seed, options).water)

    def cuts_the_map(axis: int) -> bool:
        """running along this axis (1 for top to bottom), dry only at the crossings, which are 3 rows each"""
        length = (HEIGHT, WIDTH)[axis == 0]
        bands = {
            row: sorted(cell[1 - axis] for cell in water if cell[axis] == row) for row in range(1, length - 1)
        }
        dry = {row for row, band in bands.items() if not band}
        runs = regions({(row, 0) for row in dry})
        if len(runs) != crossings or any(len(run) != 3 for run in runs):
            return False
        for row, band in bands.items():
            if band and band != list(range(band[0], band[-1] + 1)):
                return False  # each row of the river is one unbroken band
            after = bands.get(row + 1)
            if band and after and (after[-1] < band[0] or band[-1] < after[0]):
                return False  # the next row's band shares a cell's width, so no unit slips through diagonally
        return True

    assert cuts_the_map(1) or cuts_the_map(0)


@pytest.mark.parametrize("seed", range(20))
def test_forests_are_clusters_of_trees(seed):
    made = terrain(seed, TerrainOptions(forests=(2, 2), forest_size=(4, 4)))
    assert len(made.trees) == 8 and made.water == ()
    for tree in made.trees:
        near = [
            o
            for o in made.trees
            if o is not tree and max(abs(o.x - tree.x), abs(o.y - tree.y)) <= 2 * FOREST_RADIUS
        ]
        assert len(near) >= 3
    assert problems(battle(seed, made)) == []


def test_single_trees_use_the_chosen_types():
    made = terrain(1, TerrainOptions(trees=(6, 6), tree_types=("t08", "tc05")))
    assert len(made.trees) == 6 and {tree.type for tree in made.trees} <= {"t08", "tc05"}


def test_the_default_tree_types_are_all_known():
    assert set(TerrainOptions().tree_types) <= set(TREE_FOOTPRINTS)


# ---- the path between the sides


def test_terrain_never_cuts_the_connect_cells_apart():
    # a narrow map where most rivers and forests would wall one side off
    connect = [(2, 5), (17, 5)]
    options = TerrainOptions(rivers=(1, 1), crossings=(1, 1), lakes=(2, 2), forests=(2, 3))
    for seed in range(50):
        made = generate_terrain(random.Random(seed), 20, 11, options, connect=connect)
        land = playable(20, 11) - blocked(made)
        assert any(set(connect) <= group for group in regions(land)), seed


def test_connect_cells_stay_clear_without_keep_clear():
    made = generate_terrain(random.Random(2), WIDTH, HEIGHT, EVERYTHING, connect=[OWN, ENEMY])
    covered = set(made.water) | {cell for tree in made.trees for cell in footprint(tree)}
    assert OWN not in covered and ENEMY not in covered


# ---- what can go wrong


def test_too_much_terrain_for_the_map_is_a_clear_error():
    with pytest.raises(ValueError, match=r"no room for lake \d of 5 \(30 cells\) in 200 tries"):
        generate_terrain(random.Random(0), 10, 10, TerrainOptions(lakes=(5, 5), lake_size=(30, 30)))
    with pytest.raises(ValueError, match="no room for river 1 of 1"):
        generate_terrain(random.Random(0), 10, 10, TerrainOptions(rivers=(1, 1), crossings=(4, 4)))


def test_a_connect_cell_off_the_map_or_a_tiny_map_is_refused():
    with pytest.raises(ValueError, match=r"connect cells \[\(0, 5\)\] are outside the playable area"):
        generate_terrain(random.Random(0), WIDTH, HEIGHT, connect=[(0, 5), OWN])
    with pytest.raises(ValueError, match="at least 3x3"):
        generate_terrain(random.Random(0), 2, 10)


def test_every_bad_option_is_listed():
    with pytest.raises(ValueError) as error:
        TerrainOptions(
            lakes=(3, 1), river_width=(0, 1), trees=(1,), crossings=(1, "2"), tree_types=("t01", "t09")
        )
    assert str(error.value).splitlines() == [
        "bad terrain options:",
        "- river_width (0, 1): need 1 <= min <= max",
        "- crossings must be a (min, max) pair of whole numbers, not (1, '2')",
        "- lakes (3, 1): need 0 <= min <= max",
        "- trees must be a (min, max) pair of whole numbers, not (1,)",
        "- tree_types: unknown trees 't09' (known: battle/terrain.py TREE_FOOTPRINTS)",
    ]
    with pytest.raises(ValueError, match="forests and trees need at least one tree type"):
        TerrainOptions(forests=(0, 1), tree_types=())
    with pytest.raises(ValueError, match="tree_types must be a list of tree names"):
        TerrainOptions(tree_types="t01")


def test_lists_become_tuples_so_options_can_come_from_yaml():
    options = TerrainOptions(lakes=[1, 2], tree_types=["t01"])
    assert options.lakes == (1, 2) and options.tree_types == ("t01",)
