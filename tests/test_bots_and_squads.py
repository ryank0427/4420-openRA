import io
import zipfile

import pytest

from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import (
    BOTS,
    MAX_SQUAD_SIZE,
    MAX_SQUADS,
    EnemyControl,
    Scenario,
    UnitSpec,
    control_text,
    parse_control,
)
from openra_agent.battle.validate import problems
from openra_agent.squads.objectives import Objective, ObjectiveKind

OWN = [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6)]
ENEMY = [UnitSpec("e3", 15, 5), UnitSpec("e1", 16, 6)]


def battle(**fields) -> Scenario:
    return Scenario("t", 20, 12, fields.pop("own", OWN), fields.pop("enemy", ENEMY), **fields)


def map_yaml(scenario: Scenario) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(write_oramap(scenario))) as archive:
        return archive.read("map.yaml").decode().splitlines()


def owners(scenario: Scenario) -> list[str]:
    return [line.split(": ")[1] for line in map_yaml(scenario) if line.startswith("\t\tOwner: ")]


@pytest.mark.parametrize("bot", BOTS)
def test_control_text_round_trips(bot):
    assert parse_control(control_text(EnemyControl.BOT, bot)) == (EnemyControl.BOT, bot)
    assert control_text(EnemyControl.BOT, bot) == f"bot:{bot}"


@pytest.mark.parametrize("text", ["bot", "bot:", "bot:hard", "Hunt", "", "rl", "script:patrol"])
def test_anything_else_is_not_a_control(text):
    with pytest.raises(ValueError, match="must be hunt, hold or bot:<type>"):
        parse_control(text)


def test_the_bots_are_project_infos():
    assert BOTS == ("beginner", "easy", "medium", "rush", "normal", "turtle", "naval")  # §5


def test_a_bots_units_go_to_its_slot_and_no_one_else_owns_enemy_units():
    assert owners(battle(enemy_control=EnemyControl.BOT, bot="normal"))[2:] == [
        "Multi1",
        "Multi1",
        "Multi0",
        "Multi0",
    ]
    for control in (EnemyControl.HUNT, EnemyControl.HOLD):
        assert owners(battle(enemy_control=control))[2:] == ["Multi1", "Multi1", "Enemy", "Enemy"]


def test_a_bot_battle_runs_no_hunt_script():
    with zipfile.ZipFile(
        io.BytesIO(write_oramap(battle(enemy_control=EnemyControl.BOT, bot="rush")))
    ) as archive:
        assert archive.read("battle.lua").decode().startswith("local hunt = false\n")


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (
            {"enemy_control": EnemyControl.BOT},
            "a bot-controlled enemy needs a bot from beginner, easy, medium, rush, normal, turtle, naval, not None",
        ),
        (
            {"enemy_control": EnemyControl.BOT, "bot": "hard"},
            "a bot-controlled enemy needs a bot from beginner, easy, medium, rush, normal, turtle, naval, not 'hard'",
        ),
        (
            {"bot": "normal"},
            "bot 'normal' is set, but the enemy is controlled by hunt, must choose one or the other",
        ),
    ],
    ids=["no bot", "unknown bot", "bot without bot control"],
)
def test_control_rules(fields, expected):
    assert problems(battle(**fields)) == [expected]


ATTACK = ObjectiveKind.ATTACK


@pytest.mark.parametrize(
    ("objectives", "expected"),
    [
        ((), []),
        ((Objective(ATTACK),), []),
        ((Objective(ObjectiveKind.RETREAT, 1, 1),), []),
        ((Objective(ATTACK), Objective(ATTACK)), ["there are 2 objectives for 1 squads"]),
        (("attack",), ["objectives[0] 'attack' must be an Objective"]),
        ((Objective("charge"),), ["objectives[0]: kind 'charge' must be one of: attack, defend, scout"]),
        ((Objective(ATTACK, 3, None),), ["objectives[0]: its position must be two whole numbers"]),
        ((Objective(ATTACK, 2.5, 3),), ["objectives[0]: its position must be two whole numbers"]),
        (
            (Objective(ATTACK, 0, 5),),
            ["objectives[0] at (0,5) is outside the playable area, x 1-18 and y 1-10"],
        ),
        ((Objective(ATTACK, 18, 11),), ["objectives[0] at (18,11) is outside the playable area"]),
    ],
    ids=[
        "none",
        "no position",
        "any kind",
        "too many",
        "not one",
        "bad kind",
        "half a position",
        "not whole",
        "on the border",
        "below the map",
    ],
)
def test_objective_rules(objectives, expected):
    found = problems(battle(objectives=objectives))
    assert len(found) == len(expected) and all(f.startswith(e) for f, e in zip(found, expected, strict=True))


def test_two_squads_need_two_objectives_and_each_squad_reads_its_own():
    two = [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6, squad=1)]
    defend = Objective(ObjectiveKind.DEFEND, 4, 4)
    assert problems(battle(own=two, objectives=[Objective(ATTACK)])) == [
        "there are 1 objectives for 2 squads: give one per squad, in squad order, or none"
    ]
    scenario = battle(own=two, objectives=[Objective(ATTACK), defend])
    assert problems(scenario) == [] and scenario.objective_for(1) == defend
    assert battle(own=two).objective_for(1) == Objective(ATTACK)  # none given: every squad attacks


def test_squads_rules():
    assert problems(battle(own=[UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6, squad=1)])) == []
    assert problems(battle(enemy=[UnitSpec("e3", 15, 5, squad=1)])) == [
        "enemy has squads 1 but not 0: number a side's squads from 0 with no gaps"
    ]
    gap = [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6, squad=2)]
    assert problems(battle(own=gap)) == [
        "own has squads 0, 2 but not 1: number a side's squads from 0 with no gaps"
    ]


def test_six_units_split_into_two_squads_are_valid():
    split = [UnitSpec("e1", 3, 1 + y, squad=y // 3) for y in range(6)]
    assert problems(battle(own=split)) == []
    assert MAX_SQUAD_SIZE == 5 and MAX_SQUADS == 6
