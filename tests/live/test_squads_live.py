"""The squad tracker on the real server: our units' actor ids follow the scenario's order, so squads start right."""

import pytest
from support import play

from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.squads.tracker import SquadTracker

pytestmark = pytest.mark.live


def test_the_tracker_starts_each_unit_in_its_scenario_squad():
    # mixed types and squads, interleaved, so a wrong order shows up as a wrong type or cell
    own = [
        UnitSpec("1tnk", 4, 4, squad=1),
        UnitSpec("e1", 3, 10, squad=0),
        UnitSpec("e3", 5, 16, squad=1),
        UnitSpec("jeep", 6, 22, squad=0),
        UnitSpec("e1", 7, 7, squad=1),
        UnitSpec("2tnk", 8, 13, squad=0),
        UnitSpec("e2", 9, 19, squad=1),
    ]
    enemy = [UnitSpec("e1", 44, 8), UnitSpec("e1", 44, 20)]  # held far away, so nothing moves before we look
    battle = Scenario("squad_start", 48, 32, own, enemy, EnemyControl.HOLD)
    with play(write_oramap(battle)) as client:
        first = client.first
    tracker = SquadTracker(battle)
    tracker.update(first)
    cells = {u.actor_id: (u.type, u.cell_x, u.cell_y) for u in first.own_units}
    got = {squad: [cells[actor_id] for actor_id in tracker.members(squad)] for squad in tracker.squads()}
    want = {squad: [(spec.type, spec.x, spec.y) for spec in own if spec.squad == squad] for squad in (0, 1)}
    assert got == want and tracker.reserve() == ()
