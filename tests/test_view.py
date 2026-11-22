"""The viewer's text lines (no server needed)."""

import dataclasses

import pytest

from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.battle.view import header_line


@pytest.mark.parametrize(
    ("control", "text"), [(EnemyControl.HUNT, "enemy hunts"), (EnemyControl.HOLD, "enemy holds")]
)
def test_header_says_how_the_enemy_is_controlled(control, text):
    assert text in header_line(small_battle(0, enemy_control=control))


def test_header_names_the_bot():
    scenario = dataclasses.replace(small_battle(0), enemy_control=EnemyControl.BOT, bot="rush")
    assert "enemy is the rush bot" in header_line(scenario)
