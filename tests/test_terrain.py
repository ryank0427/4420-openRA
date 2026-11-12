import io
import struct
import zipfile

import pytest

from openra_agent.battle.oramap import map_bin, write_oramap
from openra_agent.battle.scenario import Scenario, TreeSpec, UnitSpec
from openra_agent.battle.terrain import TREE_FOOTPRINTS, blocked_cells, footprint
from openra_agent.battle.validate import problems

OWN = [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6)]
ENEMY = [UnitSpec("e3", 15, 5)]


def battle(trees=(), water=(), own=OWN, enemy=ENEMY) -> Scenario:
    return Scenario("t", 20, 12, own, enemy, trees=trees, water=water)


def map_files(scenario: Scenario) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(write_oramap(scenario))) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_the_tree_table_is_project_infos():
    assert sorted(TREE_FOOTPRINTS) == sorted(
        [f"t{n:02}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17)]
        + [f"tc0{n}" for n in range(1, 6)]
    )


@pytest.mark.parametrize(
    ("tree", "blocked", "size"),
    [
        (TreeSpec("t01", 10, 10), [(10, 11)], 4),  # __ / x_
        (TreeSpec("t08", 10, 10), [(10, 10)], 2),  # x_
        (TreeSpec("t10", 10, 10), [(10, 11), (11, 11)], 4),  # __ / xx
        (TreeSpec("tc04", 2, 3), [(2, 4), (3, 4), (4, 4), (2, 5)], 12),  # ____ / xxx_ / x___
        (TreeSpec("tc05", 18, 12), [(20, 12), (18, 13), (19, 13), (20, 13), (19, 14), (20, 14)], 12),
    ],
)
def test_a_trees_footprint_and_blocked_cells(tree, blocked, size):
    assert blocked_cells(tree) == blocked
    assert len(footprint(tree)) == size and set(blocked) <= set(footprint(tree))


def test_a_scenario_has_no_terrain_unless_given_and_keeps_it_as_tuples():
    assert (battle().trees, battle().water) == ((), ())
    scenario = battle([TreeSpec("t01", 8, 2)], [[9, 9], (10, 9)])
    assert scenario.trees == (TreeSpec("t01", 8, 2),) and scenario.water == ((9, 9), (10, 9))
    assert scenario == battle([TreeSpec("t01", 8, 2)], [(9, 9), (10, 9)])


def test_water_is_template_1_in_map_bin():
    data = map_bin(5, 3, [(2, 1), (4, 2)])
    tiles = [struct.unpack_from("<HB", data, 17 + 3 * index) for index in range(15)]
    by_cell = {(x, y): tiles[x * 3 + y] for x in range(5) for y in range(3)}  # column-major
    assert by_cell[(2, 1)] == by_cell[(4, 2)] == (1, 0)
    assert all(template == 255 for cell, (template, _) in by_cell.items() if cell not in {(2, 1), (4, 2)})


def test_without_water_the_map_bin_is_as_before():
    assert map_bin(20, 12) == map_bin(20, 12, ())
    assert map_files(battle())["map.bin"] == map_bin(20, 12)


def test_trees_are_neutral_actors_after_both_armies():
    lines = (
        map_files(battle([TreeSpec("t01", 8, 2), TreeSpec("tc05", 9, 7)]))["map.yaml"].decode().splitlines()
    )
    actors = [line.split(": ")[1] for line in lines if line.startswith("\tActor")]
    assert actors == [
        "mpspawn",
        "mpspawn",
        "e1",
        "1tnk",
        "e3",
        "t01",
        "tc05",
    ]  # unit ids still follow the slots
    tree = lines.index("\tActor5: t01")
    assert lines[tree + 1 : tree + 4] == [
        "\t\tOwner: Neutral",
        "\t\tLocation: 8,2",
        "\tActor6: tc05",
    ]  # no facing


def test_valid_terrain_has_no_problems():
    # t01 at (2,5) covers (2,5), (3,5), (2,6) and (3,6) but blocks only (2,6), so our e1 at (3,5) stands on it
    tree = TreeSpec("t01", 2, 5)
    assert (3, 5) in footprint(tree) and (3, 5) not in blocked_cells(tree)
    assert problems(battle([tree], [(10, 3), (10, 4)])) == []


@pytest.mark.parametrize(
    ("trees", "water", "expected"),
    [
        (
            [TreeSpec("t09", 8, 2)],
            [],
            ["trees[0] t09 at (8,2): unknown tree type 't09' (known: battle/terrain.py TREE_FOOTPRINTS)"],
        ),
        (
            [TreeSpec("tc04", 16, 2)],
            [],
            ["trees[0] tc04 at (16,2): its footprint reaches outside the playable area"],
        ),
        ([TreeSpec("t01", 8, "2")], [], ["trees[0] t01 at (8,2): its position must be whole numbers"]),
        ([], [(0, 3)], ["water cell (0,3) is outside the playable area"]),
        ([], [(9, 3), (9, 3)], ["water cell (9,3) is listed twice"]),
        ([], [(9, "3")], ["water[0] (9, '3') must be a cell, two whole numbers"]),
        (
            [TreeSpec("t01", 9, 2)],
            [(9, 3)],
            ["trees[0] t01 at (9,2) blocks (9,3), which water already blocks"],
        ),
        (
            [TreeSpec("t01", 9, 2), TreeSpec("t08", 9, 3)],
            [],
            ["trees[1] t08 at (9,3) blocks (9,3), which trees[0] t01 at (9,2) already blocks"],
        ),
        ([], [(3, 5)], ["own[0] e1 at (3,5) stands on a cell that is water"]),
        (
            [TreeSpec("t08", 15, 5)],
            [],
            ["enemy[0] e3 at (15,5) stands on a cell that is blocked by trees[0] t08 at (15,5)"],
        ),
    ],
    ids=[
        "unknown tree",
        "tree off the map",
        "tree position",
        "water off the map",
        "water twice",
        "water cell",
        "tree on water",
        "tree on tree",
        "unit on water",
        "unit under a tree",
    ],
)
def test_each_terrain_rule(trees, water, expected):
    assert problems(battle(trees, water)) == expected
