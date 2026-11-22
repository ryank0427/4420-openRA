"""
Squads on the real server: our units' actor ids follow the scenario's order, so squads start right, and the squad
manager plays battles with two squads, one policy commanding each squad's units only
"""

import contextlib

import pytest
from support import TICKS, TIMEOUT, play, server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.interfaces import Agent, CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.squads.manager import SquadManager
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


# squads apart, against hunting enemies; squads mixed together, against holding enemies
APART = Scenario(
    "squads_apart",
    40,
    30,
    [UnitSpec(t, 4, y, squad=0) for t, y in zip(("e1", "e1", "e3", "1tnk"), range(4, 8), strict=True)]
    + [UnitSpec(t, 4, y, squad=1) for t, y in zip(("e1", "e3", "2tnk"), range(21, 24), strict=True)],
    [UnitSpec("e1", 34, y, squad=y // 20) for y in (4, 5, 6, 21, 22, 23)],
    EnemyControl.HUNT,
)
MIXED = Scenario(
    "squads_mixed",
    40,
    30,
    [UnitSpec(t, 5, 8 + y, squad=y % 2) for y, t in enumerate(("e1", "1tnk", "e3", "e1", "jeep", "e1"))],
    [UnitSpec("e1", 30, y) for y in (8, 10, 12, 14)],
    EnemyControl.HOLD,
)


class Recording(Agent):
    """AttackNearest, recording each call: the memory it was given, the units it saw and the units it ordered"""

    def __init__(self) -> None:
        self.inner = AttackNearest()
        self.calls: list[tuple[int, list[tuple[int, str, int, int]], set[int]]] = []

    def act(self, state, memory):
        action = self.inner.act(state, memory)
        seen = [(u.actor_id, u.type, u.cell_x, u.cell_y) for u in state.own_units]
        self.calls.append((id(memory), seen, {c.actor_id for c in action.commands}))
        return action


@contextlib.contextmanager
def battles():
    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=TIMEOUT)
    try:
        yield BattleEnv(client, 1500, TICKS, RewardWeights())
    finally:
        client.close()


@pytest.mark.parametrize("battle", [APART, MIXED], ids=lambda b: b.name)
def test_two_squads_share_one_policy_and_each_commands_only_its_own_units(battle):
    agent = Recording()
    manager = SquadManager(agent)
    steps: list[set[int]] = []
    with battles() as env:
        summary = play_battle(
            env,
            battle,
            manager,
            CommandsCodec(),
            lambda n, before, commands, after: steps.append({c.actor_id for c in commands}),
        )
    squads: dict[int, list[tuple[list[tuple[int, str, int, int]], set[int]]]] = {}
    for memory, seen, ordered in agent.calls:  # one memory per squad, first used in squad order
        squads.setdefault(memory, []).append((seen, ordered))
    assert len(squads) == 2
    members = []
    for squad, calls in enumerate(squads.values()):
        planned = sorted((s.type, s.x, s.y) for s in battle.own if s.squad == squad)
        assert sorted(seen[1:] for seen in calls[0][0]) == planned, (
            squad
        )  # its first view is its scenario squad
        ids = {seen[0] for seen in calls[0][0]}
        assert all(ordered <= {seen[0] for seen in saw} <= ids for saw, ordered in calls), squad
        members.append(ids)
    assert any(ordered & members[0] and ordered & members[1] for ordered in steps)  # both squads in one step
    assert manager.dropped == [] and summary.invalid_actions == 0
    assert summary.outcome in ("win", "lose"), summary
