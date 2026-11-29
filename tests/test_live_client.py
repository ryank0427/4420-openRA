"""The live client's logic, against a stand-in for the OpenRA-RL connection (no server needed)."""

import dataclasses
from types import SimpleNamespace

import pytest
from openra_env.models import EconomyInfo, MapInfoModel, MilitaryInfo, OpenRAObservation, UnitInfoModel

from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.core.live_client import LiveGameClient, SessionLost, _to_command_model
from openra_agent.core.types import Command, Result, Verb


def raw(tick: int, units=(), enemies=(), done=False, result="") -> OpenRAObservation:
    return OpenRAObservation(
        tick=tick,
        economy=EconomyInfo(),
        military=MilitaryInfo(),
        map_info=MapInfoModel(width=32, height=24, map_name="m"),
        units=list(units),
        visible_enemies=list(enemies),
        done=done,
        result=result,
    )


class StandIn:
    """Plays the OpenRA-RL sync client: each reset/step returns the next prepared observation.

    Like the real one, it reports `done` and `reward` only on the result, never inside the observation.
    """

    def __init__(self, observations, fail_on_step: bool = False) -> None:
        self.observations = list(observations)
        self.fail_on_step = fail_on_step
        self.reset_kwargs = None
        self.actions = []
        self.closed = False

    def _next(self):
        prepared = self.observations.pop(0)
        hidden = prepared.model_copy(update={"done": False, "reward": None})
        return SimpleNamespace(observation=hidden, done=prepared.done, reward=prepared.reward)

    def reset(self, **kwargs):
        self.reset_kwargs = kwargs
        return self._next()

    def step(self, action):
        if self.fail_on_step and self.reset_kwargs and len(self.actions) >= 1:
            raise ConnectionError("dropped")
        self.actions.append(action)
        return self._next()

    def close(self):
        self.closed = True


def client_with(stand_in: StandIn) -> LiveGameClient:
    client = LiveGameClient("http://x", ticks_per_step=10, map_writer=lambda scenario: b"zip")

    def connected():
        if client._env is None:  # a new connection, like the real `_connected`
            client._env = stand_in
        return client._env

    client._connected = connected  # type: ignore[method-assign]
    return client


TANK = UnitInfoModel(
    actor_id=5, type="1tnk", cell_x=3, cell_y=4, hp_percent=0.5, attack_range=4608, is_idle=False
)
RIFLE = UnitInfoModel(actor_id=9, type="e1", cell_x=20, cell_y=4, hp_percent=1.0, attack_range=5120)
BARRACKS = UnitInfoModel(actor_id=7, type="barr", is_building=True)


def test_reset_uploads_a_new_map_and_returns_the_first_real_state():
    stand_in = StandIn([raw(0), raw(10, [TANK, BARRACKS], [RIFLE])])
    obs = client_with(stand_in).reset(small_battle(0))
    assert stand_in.reset_kwargs["map_name"].startswith("oa_small_0_")
    assert stand_in.reset_kwargs["map_data"] == "emlw"  # base64 of b"zip"
    assert stand_in.reset_kwargs["bot_type"] == ""
    assert stand_in.actions[0].commands == []  # the empty step that unpauses the game
    assert obs.tick == 10 and (obs.map_width, obs.map_height) == (32, 24)
    (tank,) = obs.own_units  # buildings are left out
    assert (tank.actor_id, tank.hp, tank.attack_range, tank.is_idle) == (5, 0.5, 4.5, False)
    assert obs.enemy_units[0].attack_range == 5.0


def test_reset_sends_the_scenarios_bot_when_the_enemy_is_one():
    stand_in = StandIn([raw(0), raw(10)])
    scenario = dataclasses.replace(small_battle(0), enemy_control=EnemyControl.BOT, bot="normal")
    client_with(stand_in).reset(scenario)
    assert stand_in.reset_kwargs["bot_type"] == "normal"


@pytest.mark.parametrize("control", [EnemyControl.HUNT, EnemyControl.HOLD])
def test_reset_keeps_the_clients_bot_type_when_the_enemy_isnt_a_bot(control):
    stand_in = StandIn([raw(0), raw(10)])
    client = client_with(stand_in)
    client.bot_type = "easy"
    client.reset(small_battle(0, enemy_control=control))
    assert stand_in.reset_kwargs["bot_type"] == "easy"


def test_reset_passes_a_seed_to_the_server_and_leaves_it_out_when_there_is_none():
    stand_in = StandIn([raw(0), raw(10), raw(0), raw(10)])
    client = client_with(stand_in)
    client.reset(small_battle(0), seed=123)
    assert stand_in.reset_kwargs["seed"] == 123
    client.reset(small_battle(0))
    assert "seed" not in stand_in.reset_kwargs  # the server then picks its own


def test_two_resets_never_reuse_a_map_name():
    stand_in = StandIn([raw(0), raw(10), raw(0), raw(10)])
    client = client_with(stand_in)
    client.reset(small_battle(0))
    first = stand_in.reset_kwargs["map_name"]
    client.reset(small_battle(0))
    assert stand_in.reset_kwargs["map_name"] != first


def test_a_server_with_the_wrong_tick_setting_is_refused():
    with pytest.raises(RuntimeError, match="TICKS_PER_STEP=10"):
        client_with(StandIn([raw(0), raw(1)])).reset(small_battle(0))


def test_step_converts_commands_and_the_result():
    stand_in = StandIn([raw(0), raw(10, [TANK]), raw(20, [TANK], done=True, result="win")])
    client = client_with(stand_in)
    client.reset(small_battle(0))
    obs = client.step([Command(Verb.ATTACK, 5, target_actor_id=9)])
    sent = stand_in.actions[-1].commands[0]
    assert (sent.action.value, sent.actor_id, sent.target_actor_id, sent.target_x) == ("attack", 5, 9, 0)
    assert obs.done and obs.result is Result.WIN


def test_orders_for_actors_that_arent_ours_are_dropped():
    stand_in = StandIn([raw(0), raw(10, [TANK, BARRACKS], [RIFLE]), raw(20, [TANK, BARRACKS], [RIFLE])])
    client = client_with(stand_in)
    client.reset(small_battle(0))
    enemy_order = Command(Verb.MOVE, RIFLE.actor_id, target_x=1, target_y=1)
    client.step(
        [
            enemy_order,
            Command(Verb.ATTACK, TANK.actor_id, target_actor_id=RIFLE.actor_id),
            Command(Verb.SET_RALLY_POINT, BARRACKS.actor_id, target_x=2, target_y=2),
            Command(Verb.TRAIN, item_type="e1"),  # names no actor
        ]
    )
    assert [c.actor_id for c in stand_in.actions[-1].commands] == [TANK.actor_id, BARRACKS.actor_id, 0]
    assert client.rejected == [enemy_order]


def test_no_call_reaches_the_server_after_the_game_ends():
    stand_in = StandIn(
        [raw(0), raw(10, [TANK]), raw(20, [TANK], done=True, result="win"), raw(0), raw(10, [TANK])]
    )
    client = client_with(stand_in)
    client.reset(small_battle(0))
    final = client.step([])
    sent = len(stand_in.actions)
    assert client.step([]) is final and len(stand_in.actions) == sent
    assert not client.reset(small_battle(0)).done  # a new game starts over


def test_the_client_knows_its_ticks_per_step_from_when_it_was_made():
    assert client_with(StandIn([])).ticks_per_step == 10


def test_a_dropped_connection_loses_the_episode_and_the_next_reset_reconnects():
    stand_in = StandIn([raw(0), raw(10)], fail_on_step=True)
    client = client_with(stand_in)
    client.reset(small_battle(0))
    with pytest.raises(SessionLost):
        client.step([])
    assert stand_in.closed and client._env is None
    with pytest.raises(SessionLost):
        client.step([])  # no session until the next reset


def test_every_verb_maps_to_an_openra_rl_action():
    for verb in Verb:
        assert _to_command_model(Command(verb, 1)).action.value == verb.value
