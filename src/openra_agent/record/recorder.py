"""
records every step as an agent plays
a run folder holds:
    meta.json- the conditions where this battle was recorded (fingerprint, machine, git commit, etc.)
    battles.json- short summary of results of all episodes in suite
    episodes/<episode number>/episode.json- scenario and battle summary for one episode
    steps.jsonl.gz- all relevant information for each step of the episode line by line
"""

import gzip
import json
import shutil
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from openra_agent.battle.env import BattleStep, BattleSummary
from openra_agent.battle.parallel import BattleJob, JobResult, MakeAgent, MakeClient, live_client, play_many
from openra_agent.battle.presets import preset_data, scenario_from_data
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import Scenario
from openra_agent.battle.terrain import Terrain
from openra_agent.core.config import Config
from openra_agent.core.interfaces import Agent, LayerAction
from openra_agent.core.provenance import start_run
from openra_agent.core.types import Command, StepSettings
from openra_agent.record.serialize import (
    action_data,
    action_from,
    command_data,
    command_from,
    view_data,
    view_from,
)
from openra_agent.squads.action import ACTION_VERSION, SquadAction, decode, encode, same_action
from openra_agent.squads.manager import SquadManager, SquadStep
from openra_agent.squads.objectives import OBJECTIVE_VERSION
from openra_agent.squads.observation import SquadObservation

RECORD_VERSION = 1
BATTLES = "battles.jsonl"
EPISODES = "episodes"
EPISODE = "episode.json"
STEPS = "steps.jsonl.gz"
PARTIAL = ".partial"  # active recording of a currently ongoing battle, file is deleted if battle fails


def formats() -> dict[str, int]:
    return {"action": ACTION_VERSION, "objective": OBJECTIVE_VERSION, "record": RECORD_VERSION}


def episode_name(index: int) -> str:
    return f"{index:05d}"


@dataclass(frozen=True)
class Recorder:

    folder: Path  # run folder
    agent: str  # the agent's name

    def start(self, index: int, job: BattleJob, worker: int, attempt: int, agent: Agent) -> "EpisodeRecorder":
        if not isinstance(agent, SquadManager):
            raise TypeError(
                f"only a SquadManager's squad actions can be recorded, not {type(agent).__name__}'s"
            )
        info = {"index": index, "seed": job.seed, "worker": worker, "attempt": attempt, "agent": self.agent}
        return EpisodeRecorder(self.folder / EPISODES / episode_name(index), job.scenario, info, agent)


class EpisodeRecorder:

    def __init__(self, folder: Path, scenario: Scenario, info: dict, manager: SquadManager) -> None:
        if folder.exists():
            raise FileExistsError(f"{folder} is already recorded")
        self.folder = folder
        self.partial = folder.with_name(folder.name + PARTIAL)
        self.scenario = scenario
        self.info = info
        shutil.rmtree(self.partial, ignore_errors=True)
        self.partial.mkdir(parents=True)
        self._file = gzip.open(self.partial / STEPS, "wt", encoding="utf-8", newline="\n")  # noqa: SIM115
        self._pending: list[SquadStep] = []
        self._steps = 0
        self._manager = manager
        self._previous = manager.on_squad_action
        manager.on_squad_action = self._squad_step

    def _squad_step(self, step: SquadStep) -> None:
        self._pending.append(step)
        if self._previous is not None:
            self._previous(step)

    def battle_step(self, step: BattleStep) -> None:
        self._steps += 1
        line = {
            "step": self._steps,
            "reward": step.reward,
            "done": step.done,
            "outcome": step.outcome,
            "squads": [_squad_data(squad_step) for squad_step in self._pending],
        }
        self._pending = []
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")

    def finish(self, summary: BattleSummary) -> None:
        self._detach()
        self._file.close()
        if self._pending:
            raise RuntimeError(f"{len(self._pending)} squad actions came after the battle's last step")
        episode = {
            "record_version": RECORD_VERSION,
            **self.info,
            "scenario": preset_data(self.scenario),
            "summary": summary.to_dict(),
        }
        (self.partial / EPISODE).write_text(json.dumps(episode, indent=1), encoding="utf-8", newline="\n")
        self.partial.rename(self.folder)

    def discard(self) -> None:
        self._detach()
        try:
            self._file.close()
        finally:
            shutil.rmtree(self.partial, ignore_errors=True)

    def _detach(self) -> None:
        self._manager.on_squad_action = self._previous


def _squad_data(step: SquadStep) -> dict:
    return {
        "squad": step.squad,
        "view": view_data(step.view),
        "action": action_data(step.action),
        "label": action_data(step.label),
        "action_vector": _vector(step.action),
        "label_vector": _vector(step.label),
        "commands": [command_data(command) for command in step.commands],
    }


def _vector(action: LayerAction) -> list[float] | None:
    return encode(action) if isinstance(action, SquadAction) else None


def new_recording(config: Config, name: str, server_pool: dict | None = None) -> Path:
    folder = start_run(config, f"record_{name}", formats(), server_pool)
    (folder / EPISODES).mkdir()
    return folder


def record_many(
    folder: Path,
    jobs: Sequence[BattleJob],
    make_agent: MakeAgent,
    *,
    agent: str,
    urls: Sequence[str],
    settings: StepSettings,
    weights: RewardWeights | None = None,
    make_client: MakeClient = live_client,
    retries: int = 1,
    processes: bool = True,
    on_result: Callable[[JobResult], None] | None = None,
) -> list[JobResult]:
    if not (folder / "meta.json").is_file():
        raise FileNotFoundError(f"{folder} isn't a run folder: make one with new_recording")
    sample = make_agent()
    if not isinstance(sample, SquadManager):
        raise TypeError(f"only a SquadManager's squad actions can be recorded, not {type(sample).__name__}'s")
    (folder / EPISODES).mkdir(exist_ok=True)
    with (folder / BATTLES).open("a", encoding="utf-8", newline="\n") as battles:

        def listed(result: JobResult) -> None:
            line = {
                "index": result.index,
                "scenario": result.job.scenario.name,
                "seed": result.job.seed,
                "worker": result.worker,
                "attempts": result.attempts,
                "outcome": result.summary.outcome if result.summary is not None else None,
                "error": result.error,
                "recorded": result.summary is not None,
            }
            battles.write(json.dumps(line, sort_keys=True) + "\n")
            battles.flush()
            if on_result is not None:
                on_result(result)

        return play_many(
            urls,
            jobs,
            make_agent,
            settings=settings,
            weights=weights,
            make_client=make_client,
            retries=retries,
            processes=processes,
            on_result=listed,
            recorder=Recorder(folder, agent),
        )


@dataclass(frozen=True)
class SquadRecord:
    squad: int
    view: SquadObservation
    action: LayerAction
    label: LayerAction
    action_vector: tuple[float, ...] | None
    label_vector: tuple[float, ...] | None
    commands: tuple[Command, ...]


@dataclass(frozen=True)
class RecordedStep:
    step: int
    reward: float  # reward for only this step, except battle reward is recorded on the final step
    done: bool
    outcome: str | None
    squads: tuple[SquadRecord, ...]


@dataclass(frozen=True)
class Episode:
    index: int
    scenario: Scenario
    seed: int | None
    worker: int
    attempt: int
    agent: str
    summary: BattleSummary
    steps: tuple[RecordedStep, ...]


@dataclass(frozen=True)
class Recording:
    folder: Path
    meta: dict
    battles: tuple[dict, ...]

    def episode_folders(self) -> list[Path]:
        return sorted(
            path for path in (self.folder / EPISODES).iterdir() if path.is_dir() and path.suffix != PARTIAL
        )

    def episodes(self) -> Iterator[Episode]:
        for path in self.episode_folders():
            yield read_episode(path)


def read_run(folder: Path) -> Recording:
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{folder} isn't a recorded run: it has no meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    stored = meta.get("formats", {})
    if stored.get("record") != RECORD_VERSION or stored.get("action") != ACTION_VERSION:
        raise ValueError(f"{folder} was recorded with formats {stored}; this code reads {formats()}")
    battles_path = folder / BATTLES
    lines = battles_path.read_text(encoding="utf-8").splitlines() if battles_path.is_file() else []
    return Recording(folder, meta, tuple(json.loads(line) for line in lines if line.strip()))


def read_episode(folder: Path) -> Episode:
    data = json.loads((folder / EPISODE).read_text(encoding="utf-8"))
    scenario = scenario_from_data(data["scenario"], folder / EPISODE)
    terrain = Terrain(tuple(scenario.trees), tuple(scenario.water))
    with gzip.open(folder / STEPS, "rt", encoding="utf-8") as file:
        steps = tuple(_step_from(json.loads(line), terrain) for line in file if line.strip())
    return Episode(
        data["index"],
        scenario,
        data["seed"],
        data["worker"],
        data["attempt"],
        data["agent"],
        BattleSummary(**data["summary"]),
        steps,
    )


def _step_from(data: dict, terrain: Terrain) -> RecordedStep:
    return RecordedStep(
        data["step"],
        data["reward"],
        data["done"],
        data["outcome"],
        tuple(
            SquadRecord(
                squad["squad"],
                view_from(squad["view"], terrain),
                action_from(squad["action"]),
                action_from(squad["label"]),
                _tuple(squad["action_vector"]),
                _tuple(squad["label_vector"]),
                tuple(command_from(command) for command in squad["commands"]),
            )
            for squad in data["squads"]
        ),
    )


def _tuple(vector: list[float] | None) -> tuple[float, ...] | None:
    return None if vector is None else tuple(vector)



def check_run(folder: Path) -> list[str]:
    recording = read_run(folder)
    found = []
    listed = {line["index"] for line in recording.battles if line["recorded"]}
    folders = {int(path.name) for path in recording.episode_folders()}
    found += [
        f"battle {index} is listed as recorded but has no episode" for index in sorted(listed - folders)
    ]
    found += [f"episode {index} isn't listed in {BATTLES}" for index in sorted(folders - listed)]
    found += [f"{path.name} was left unfinished" for path in (folder / EPISODES).glob(f"*{PARTIAL}")]
    for episode in recording.episodes():
        found += [f"episode {episode.index}: {problem}" for problem in episode_problems(episode)]
    return found


def episode_problems(episode: Episode) -> list[str]:
    found = []
    numbers = [step.step for step in episode.steps]
    if numbers != list(range(1, len(numbers) + 1)):
        found.append("its steps aren't numbered 1, 2, 3, ...")
    if len(numbers) != episode.summary.steps:
        found.append(f"it has {len(numbers)} steps but its summary says {episode.summary.steps}")
    if episode.steps and (not episode.steps[-1].done or episode.steps[-1].outcome != episode.summary.outcome):
        found.append(
            f"its last step doesn't end the battle with the summary's outcome, {episode.summary.outcome}"
        )
    for step in episode.steps:
        for squad in step.squads:
            for name, action, vector in (
                ("action", squad.action, squad.action_vector),
                ("label", squad.label, squad.label_vector),
            ):
                problem = _vector_problem(action, vector)
                if problem:
                    found.append(f"step {step.step}, squad {squad.squad}: the {name}'s {problem}")
    return found


def _vector_problem(action: LayerAction, vector: tuple[float, ...] | None) -> str | None:
    if not isinstance(action, SquadAction):
        return None if vector is None else "vector is stored, but it isn't a SquadAction"
    if vector is None:
        return "vector is missing"
    try:
        decoded = decode(vector)
    except ValueError as error:
        return f"vector doesn't decode: {error}"
    return None if same_action(decoded, action) else f"vector decodes to {decoded}, not {action}"
