import pytest

from openra_agent.battle.examples import FIVE_UNITS, small_battle
from openra_agent.battle.units import COSTS, army_cost

TABLE_TYPES = [
    "e1", "e2", "e3", "e4", "e6", "e7", "dog", "medi", "spy", "shok", "1tnk",
    "2tnk", "3tnk", "4tnk", "jeep", "apc", "arty", "v2rl", "ftrk", "ttnk", "ctnk",
]  # fmt: skip


def test_the_table_holds_every_type_in_project_info():
    assert list(COSTS) == TABLE_TYPES


@pytest.mark.parametrize(("unit", "cost"), [("e6", 400), ("e7", 1800), ("4tnk", 2000)])
def test_costs_the_first_version_had_wrong(unit, cost):
    assert COSTS[unit] == cost


@pytest.mark.parametrize(
    ("army", "cost"),
    [
        (FIVE_UNITS, 1300),  # 3 e1, e3, 1tnk
        (["2tnk", "e1", "e1"], 1050),  # armor_vs_rockets, our side
        (["e3", "e3", "e3"], 900),  # armor_vs_rockets, the enemy
        (["1tnk", "e1", "e1"], 900),  # outnumbered_3v4_hunt, our side
        (["e1", "e1", "e3", "e3"], 800),  # outnumbered_3v4_hunt, the enemy
        (["e6", "e7", "4tnk"], 4200),  # the three values the first version had wrong
        (["ttnk", "ctnk", "apc", "dog"], 3750),
        ([], 0),
    ],
)
def test_an_armys_cost_is_the_sum_of_its_units(army, cost):
    assert army_cost(army) == cost


def test_any_iterable_of_types_works():
    battle = small_battle(4)
    expected = sum(COSTS[spec.type] for spec in battle.own)
    assert army_cost(spec.type for spec in battle.own) == expected


def test_an_unknown_type_is_an_error_that_names_it():
    with pytest.raises(ValueError, match=r"^unknown unit type: 'tank'$"):
        army_cost(["e1", "tank"])


def test_every_unknown_type_is_named_once():
    with pytest.raises(ValueError, match=r"^unknown unit types: 'tank', 'harv'$"):
        army_cost(["tank", "e1", "harv", "tank"])


def test_the_table_cannot_be_changed_by_accident():
    with pytest.raises(TypeError):
        COSTS["e1"] = 1  # type: ignore[index]
