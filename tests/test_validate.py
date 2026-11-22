import pytest

from openra_agent.battle.examples import small_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.battle.units import COSTS, UNIT_TYPES
from openra_agent.battle.validate import ScenarioError, problems, validate

OWN = [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6)]
ENEMY = [UnitSpec("e3", 15, 5)]
BOUNDS = "the bounds of the playable area, x 1-18 and y 1-10"  # on a 20x12 map


def battle(name="t", width=20, height=12, own=OWN, enemy=ENEMY, **rest) -> Scenario:
    return Scenario(name, width, height, own, enemy, **rest)


def test_a_valid_battle_has_no_problems():
    assert problems(battle()) == []
    validate(battle())  # returns without raising


def test_example_battles_are_valid():
    for seed in range(200):
        assert problems(small_battle(seed, fog=True, enemy_control=EnemyControl.HOLD)) == []


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        (battle(own=[]), ["each side needs at least one unit, and own has none"]),
        (battle(enemy=[]), ["each side needs at least one unit, and enemy has none"]),
        (
            battle(own=[UnitSpec("e1", 0, 5)]),
            [f"own[0] e1 at (0,5) is outside {BOUNDS}"],
        ),
        (
            battle(enemy=[UnitSpec("e3", 15, 11)]),
            [f"enemy[0] e3 at (15,11) is outside {BOUNDS}"],
        ),
        (
            battle(enemy=[UnitSpec("e3", 4, 6)]),
            ["own[1] 1tnk at (4,6) and enemy[0] e3 at (4,6) are on the same cell, (4,6)"],
        ),
        (
            battle(own=[UnitSpec("tank", 3, 5)]),
            [
                "own[0] tank at (3,5): unknown unit type 'tank', see UNIT_TYPES in battle/units.py for valid options"
            ],
        ),
    ],
    ids=[
        "no own",
        "no enemy",
        "on the border",
        "off the map",
        "same cell",
        "unknown type",
    ],
)
def test_each_rule(scenario, expected):
    assert problems(scenario) == expected


@pytest.mark.parametrize(
    "name", ["gen_0", "small_4", "rifle_3v3_triangle", "Armor-vs-Rockets", "a" * 64, "console"]
)
def test_names_that_can_go_in_a_file_name(name):
    assert problems(battle(name=name)) == []


def test_three_units_on_one_cell_are_one_problem():
    own = [UnitSpec("e1", 3, 5), UnitSpec("e1", 3, 5)]
    assert problems(battle(own=own, enemy=[UnitSpec("e3", 3, 5)])) == [
        "own[0] e1 at (3,5) and own[1] e1 at (3,5) and enemy[0] e3 at (3,5) are on the same cell, (3,5)"
    ]


def test_wrong_kinds_of_value_are_problems_not_crashes():
    # what a hand-edited preset could hold
    scenario = Scenario("t", 20, 12, [UnitSpec("e1", "3", 5)], ENEMY, "hunt", "yes")  # type: ignore[arg-type]
    assert problems(scenario) == [
        "enemy_control 'hunt' must be one of: hunt, hold, bot:<type>",
        "fog must be true or false, not 'yes'",
        "own[0] e1 at (3,5): its position must be whole numbers",
    ]
    assert problems(battle(width=20.0)) == ["the map's size must be whole numbers, not 20.0x12"]


def test_every_problem_is_listed_at_once():
    scenario = Scenario(
        "bad name",
        20,
        12,
        [UnitSpec("tank", 0, 5), UnitSpec("e1", 5, 5, facing=-1), UnitSpec("e1", 5, 5)],
        [],
    )
    found = problems(scenario)
    assert len(found) == 6
    with pytest.raises(ScenarioError) as error:
        validate(scenario)
    assert error.value.problems == found
    assert str(error.value) == "scenario 'bad name' is invalid:\n- " + "\n- ".join(found)
    assert isinstance(error.value, ValueError)  # callers catching ValueError still catch it


def test_the_map_writer_refuses_an_invalid_battle():
    with pytest.raises(ScenarioError, match="unknown unit type 'tank'"):
        write_oramap(battle(own=[UnitSpec("tank", 3, 5)]))


def test_the_known_types_are_the_vocabulary():
    assert UNIT_TYPES[: len(COSTS)] == tuple(COSTS) and UNIT_TYPES[len(COSTS) :] == ("harv", "mcv")
