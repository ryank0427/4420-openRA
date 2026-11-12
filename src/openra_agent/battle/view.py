"""
prints what occurs in battle/s to terminal for manual review

"""

import contextlib
import string
from collections.abc import Callable, Iterable, Iterator

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.scenario import EnemyControl, Scenario
from openra_agent.core.config import Config, load_config
from openra_agent.core.interfaces import Agent, CommandsCodec, GameClient
from openra_agent.core.runner import EpisodeSummary, run_episode
from openra_agent.core.types import Command, Observation, Unit, Verb

Print = Callable[[str], None]

POOL_NAME = "battle"
BASE_PORT = 8300
MESSAGE_TIMEOUT = (
    150.0
)
COLUMNS = " step   tick  own  enemy  what happened"


def assign_marks(state: Observation, marks: dict[int, str]) -> None:
    """gives each unit letter for map drawing"""
    for units, letters in (
        (state.own_units, string.ascii_uppercase),
        (state.enemy_units, string.ascii_lowercase),
    ):
        for unit in units:
            if unit.actor_id not in marks:
                used = sum(mark in letters for mark in marks.values())
                marks[unit.actor_id] = letters[used % len(letters)]


def draw_map(state: Observation, marks: dict[int, str]) -> list[str]:
    """textual map of battle - made for testing - not very informative"""
    units = (*state.own_units, *state.enemy_units)
    key = " ".join(f"{marks[unit.actor_id]}={unit.type}#{unit.actor_id}" for unit in units)
    rows = [["."] * state.map_width for _ in range(state.map_height)]
    for unit in units:
        if 0 <= unit.cell_y < state.map_height and 0 <= unit.cell_x < state.map_width:
            empty = rows[unit.cell_y][unit.cell_x] == "."
            rows[unit.cell_y][unit.cell_x] = (
                marks[unit.actor_id] if empty else "*"
            )  # * is two units on a cell
    return [*("".join(row) for row in rows), key]


def describe_order(command: Command) -> str:
    verb = command.verb.value.replace("_", "-")
    if command.target_actor_id:
        return f"#{command.actor_id} {verb} #{command.target_actor_id}"
    if command.target_x is not None:
        return f"#{command.actor_id} {verb} ({command.target_x},{command.target_y})"
    return f"#{command.actor_id} {verb}"


def describe_orders(commands: Iterable[Command]) -> list[str]:
    orders = [describe_order(command) for command in commands if command.verb is not Verb.NO_OP]
    return [f"orders: {'; '.join(orders)}"] if orders else []


def _losses(side: str, old: tuple[Unit, ...], new: tuple[Unit, ...], gone: str) -> list[str]:
    now = {unit.actor_id: unit for unit in new}
    changes = []
    for unit in old:
        current = now.get(unit.actor_id)
        if current is None:
            changes.append(f"{side} #{unit.actor_id} {gone}")
        elif f"{unit.hp:.0%}" != f"{current.hp:.0%}":
            changes.append(f"{side} #{unit.actor_id} hp {unit.hp:.0%} -> {current.hp:.0%}")
    return changes


def _moved(old: tuple[Unit, ...], new: tuple[Unit, ...]) -> int:
    before = {unit.actor_id: (unit.cell_x, unit.cell_y) for unit in old}
    return sum(
        unit.actor_id in before and before[unit.actor_id] != (unit.cell_x, unit.cell_y) for unit in new
    )


def describe_changes(before: Observation, after: Observation, fog: bool) -> list[str]:
    """description of changes between observation used for testing"""
    gone = "out of sight or destroyed" if fog else "destroyed"
    changes = _losses("own", before.own_units, after.own_units, "destroyed")
    changes += _losses("enemy", before.enemy_units, after.enemy_units, gone)
    known = {unit.actor_id for unit in before.enemy_units}
    changes += [f"enemy #{unit.actor_id} seen" for unit in after.enemy_units if unit.actor_id not in known]
    own_moved = _moved(before.own_units, after.own_units)
    enemy_moved = _moved(before.enemy_units, after.enemy_units)
    if own_moved or enemy_moved:
        changes.append(f"moved: {own_moved} own, {enemy_moved} enemy")
    return changes


def step_line(step: int, after: Observation, events: list[str]) -> str:
    text = "; ".join(events) or "-"
    return f"{step:>5}  {after.tick:>5}  {len(after.own_units):>3}  {len(after.enemy_units):>5}  {text}"


def header_line(scenario: Scenario) -> str:
    own, enemy = len(scenario.own), len(scenario.enemy)
    control = {EnemyControl.HUNT: "hunts", EnemyControl.HOLD: "holds"}.get(
        scenario.enemy_control, f"is the {scenario.bot} bot"
    )
    fog = "fog on: the enemy column counts only units in sight" if scenario.fog else "fog off"
    return f"{scenario.name}: {own} v {enemy}, {scenario.width}x{scenario.height}, enemy {control}, {fog}"


def result_line(summary: EpisodeSummary, own_total: int) -> str:
    outcome = "stopped at the step limit" if summary.outcome == "truncated" else summary.outcome
    return (
        f"Result: {outcome} after {summary.steps} steps, {summary.ticks} ticks. "
        f"Own left {summary.own_units_left} of {own_total}; enemies seen left {summary.enemy_units_seen_left}."
    )


class _StepPrinter:

    def __init__(self, scenario: Scenario, client: GameClient, out: Print) -> None:
        self.scenario = scenario
        self.client = client
        self.out = out
        self.marks: dict[int, str] = {}
        self.refused = 0
        self.last: Observation | None = None

    def __call__(self, step: int, before: Observation, commands: list[Command], after: Observation) -> None:
        if self.last is None:
            self._print_map("Start", before)
            self.out(COLUMNS)
        rejected = self.client.rejected[self.refused :]
        self.refused += len(rejected)
        events = describe_orders(commands)
        events += [f"refused: {describe_order(command)}" for command in rejected]
        events += describe_changes(before, after, self.scenario.fog)
        self.out(step_line(step, after, events))
        self.last = after

    def finish(self) -> None:
        if self.last is None:
            self.out("The game was over before the first step.")
        else:
            self._print_map("End", self.last)

    def _print_map(self, title: str, state: Observation) -> None:
        assign_marks(state, self.marks)
        self.out(f"\n{title}, tick {state.tick}:")
        for line in draw_map(state, self.marks):
            self.out(line)
        self.out("")


def show(scenario: Scenario, out: Print = print) -> None:
    """prints textual map of input scenario to terminal"""
    specs = (*scenario.own, *scenario.enemy)
    units = tuple(
        Unit(actor_id, spec.type, spec.x, spec.y, 1.0, 0.0, False)
        for actor_id, spec in enumerate(specs, start=1)
    )
    own, enemy = units[: len(scenario.own)], units[len(scenario.own) :]
    state = Observation(0, scenario.width, scenario.height, own, enemy)
    marks: dict[int, str] = {}
    assign_marks(state, marks)
    out(header_line(scenario))
    out("")
    for line in draw_map(state, marks)[:-1]:
        out(line)
    out(" ".join(f"{marks[unit.actor_id]}={unit.type}" for unit in (*own, *enemy)))
    for spec in specs:
        if not (1 <= spec.x <= scenario.width - 2 and 1 <= spec.y <= scenario.height - 2):
            out(
                f"warning: {spec.type} at ({spec.x},{spec.y}) is outside the playable area, a 1-cell border all round"
            )


@contextlib.contextmanager
def _open_server(config: Config) -> Iterator[GameClient]:
    from openra_agent.battle.oramap import write_oramap
    from openra_agent.core.live_client import LiveGameClient
    from openra_agent.server.pool import Pool, PoolSpec, reset_probe

    ticks = config.get("runner.ticks_per_step")
    spec = PoolSpec.from_config(config, name=POOL_NAME, containers=1, sessions=1, base_port=BASE_PORT)
    pool = Pool(spec, reset_probe(write_oramap, ticks))
    pool.stop()
    client = None
    try:
        pool.start()
        client = LiveGameClient(pool.servers[0].url, ticks, write_oramap, message_timeout=MESSAGE_TIMEOUT)
        yield client
    finally:
        if client is not None:
            client.close()
        pool.stop()


def watch_all(
    scenarios: Iterable[Scenario],
    agent: Agent | None = None,
    config: Config | None = None,
    out: Print = print,
    client: GameClient | None = None,
) -> list[EpisodeSummary]:
    """runs each input scenario on server and prints info at each step - used for testing"""
    config = config or load_config()
    agent = agent or AttackNearest()
    summaries = []
    with contextlib.nullcontext(client) if client is not None else _open_server(config) as game:
        for scenario in scenarios:
            out(header_line(scenario))
            printer = _StepPrinter(scenario, game, out)
            summary = run_episode(
                game,
                scenario,
                agent,
                CommandsCodec(),
                max_steps=config.get("runner.max_steps"),
                ticks_per_step=config.get("runner.ticks_per_step"),
                on_step=printer,
            )
            printer.finish()
            out(result_line(summary, len(scenario.own)))
            out("")
            summaries.append(summary)
    return summaries


def watch(
    scenario: Scenario,
    agent: Agent | None = None,
    config: Config | None = None,
    out: Print = print,
    client: GameClient | None = None,
) -> EpisodeSummary:
    return watch_all([scenario], agent, config, out, client)[0]
