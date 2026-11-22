from __future__ import annotations

import base64
import contextlib
import logging
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

from openra_env.client import OpenRAEnv
from openra_env.models import ActionType, CommandModel, OpenRAAction, OpenRAObservation, UnitInfoModel

from openra_agent.core.types import Command, Observation, Result, Unit

if TYPE_CHECKING:
    from openra_agent.battle.scenario import Scenario

log = logging.getLogger(__name__)

WDIST_PER_CELL = 1024
CONNECT_ATTEMPTS = 3


class SessionLost(RuntimeError):
    """connection to the session was lost during the episode"""


class LiveGameClient:
    def __init__(
        self,
        url: str,
        ticks_per_step: int,
        map_writer: Callable[[Scenario], bytes],
        bot_type: str = "",
        message_timeout: float = 180.0,
    ) -> None:
        self.url = url
        self.ticks_per_step = ticks_per_step
        self.map_writer = map_writer
        self.bot_type = bot_type
        self.message_timeout = message_timeout
        self.last_raw: OpenRAObservation | None = None  # server's full raw observation
        self.rejected: list[Command] = []  # commands rejected this episode - ex: invalid actions
        self._last: Observation | None = None
        self._env = None

    def reset(self, scenario: Scenario) -> Observation:
        self._last = None
        self.rejected = []
        map_name = f"oa_{scenario.name}_{uuid.uuid4().hex[:8]}.oramap"
        map_data = base64.b64encode(self.map_writer(scenario)).decode("ascii")
        env = self._connected()
        try:
            start = env.reset(
                map_data=map_data, map_name=map_name, bot_type=self._bot_for(scenario)
            ).observation
            first = _with_done_and_reward(env.step(OpenRAAction(commands=[])))
        except Exception as error:
            self._drop()
            raise SessionLost(f"reset failed: {error!r}") from error
        advanced = first.tick - start.tick
        if advanced != self.ticks_per_step and not first.done:
            raise RuntimeError(
                f"the server advanced {advanced} ticks in one step, expected {self.ticks_per_step}: "
                f"start its container with TICKS_PER_STEP={self.ticks_per_step}"
            )
        log.debug(
            "reset %s as %s (bot %r), tick %d", scenario.name, map_name, self._bot_for(scenario), first.tick
        )
        return self._convert(first)

    def step(self, commands: list[Command], ticks: int) -> Observation:
        if ticks != self.ticks_per_step:
            raise ValueError(f"this server advances {self.ticks_per_step} ticks per step, not {ticks}")
        if self._last is not None and self._last.done:
            return self._last
        if self._env is None:
            raise SessionLost("no session: reset first")
        action = OpenRAAction(
            commands=[_to_command_model(command) for command in self._own_orders_only(commands)]
        )
        try:
            raw = _with_done_and_reward(self._env.step(action))
        except Exception as error:
            self._drop()
            raise SessionLost(f"step failed: {error!r}") from error
        return self._convert(raw)

    def close(self) -> None:
        self._drop()

    def _bot_for(self, scenario: Scenario) -> str:
        if scenario.enemy_control.value == "bot" and scenario.bot:
            return scenario.bot
        return self.bot_type

    def _own_orders_only(self, commands: list[Command]) -> list[Command]:
        """stops agent from sending commands to enemy team"""
        raw = self.last_raw
        own = {actor.actor_id for actor in (*raw.units, *raw.buildings)} if raw is not None else set()
        allowed = []
        for command in commands:
            if command.actor_id and command.actor_id not in own:
                log.warning("dropped an order for actor %d, which isn't ours: %s", command.actor_id, command)
                self.rejected.append(command)
            else:
                allowed.append(command)
        return allowed

    def _connected(self):
        if self._env is not None:
            return self._env
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            try:
                env = OpenRAEnv(base_url=self.url, message_timeout_s=self.message_timeout).sync()
                env.connect()
                self._env = env
                return env
            except Exception as error:
                if attempt == CONNECT_ATTEMPTS:
                    raise ConnectionError(f"can't reach the game server at {self.url}: {error!r}") from error
                log.warning("connecting to %s failed (%r), retrying", self.url, error)
                time.sleep(2 * attempt)
        raise AssertionError("unreachable")

    def _drop(self) -> None:
        if self._env is not None:
            with contextlib.suppress(Exception):  # the connection is being abandoned anyway
                self._env.close()
            self._env = None

    def _convert(self, raw: OpenRAObservation) -> Observation:
        self.last_raw = raw
        self._last = Observation(
            tick=raw.tick,
            map_width=raw.map_info.width,
            map_height=raw.map_info.height,
            own_units=tuple(_to_unit(u) for u in raw.units if not u.is_building),
            enemy_units=tuple(_to_unit(u) for u in raw.visible_enemies if not u.is_building),
            done=raw.done,
            result=Result(raw.result) if raw.result in ("win", "lose") else None,
            kills_cost=raw.military.kills_cost,
            deaths_cost=raw.military.deaths_cost,
            server_reward=None if raw.reward is None else float(raw.reward),
        )
        return self._last


def _with_done_and_reward(step_result) -> OpenRAObservation:
    return step_result.observation.model_copy(update={"done": step_result.done, "reward": step_result.reward})


def _to_command_model(command: Command) -> CommandModel:
    return CommandModel(
        action=ActionType(command.verb.value),
        actor_id=command.actor_id or 0,
        target_actor_id=command.target_actor_id or 0,
        target_x=command.target_x or 0,
        target_y=command.target_y or 0,
        item_type=command.item_type or "",
        queued=command.queued,
    )


def _to_unit(unit: UnitInfoModel) -> Unit:
    return Unit(
        actor_id=unit.actor_id,
        type=unit.type,
        cell_x=unit.cell_x,
        cell_y=unit.cell_y,
        hp=unit.hp_percent,  # value 0-1
        attack_range=unit.attack_range / WDIST_PER_CELL,
        is_idle=unit.is_idle,
    )
