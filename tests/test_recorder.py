"""Step 8.1: the recorder stores every squad's step as an agent plays, and reads it back exactly."""

import dataclasses
import functools
import gzip
import json
import shutil

import pytest
from fake_game import FakeGame

from openra_agent.agents import make_agent
from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.agents.teacher import Teacher
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.parallel import BattleJob, play_many
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import TreeSpec
from openra_agent.battle.terrain import Terrain
from openra_agent.core.config import load_config
from openra_agent.core.interfaces import CommandsAction, CommandsCodec
from openra_agent.core.types import Command, Observation, Result, StepSettings, Unit, Verb
from openra_agent.eval.mixes import TRAINING_SEEDS, mix
from openra_agent.record import serialize
from openra_agent.record.recorder import (
    BATTLES,
    EPISODES,
    STEPS,
    Recorder,
    check_run,
    formats,
    new_recording,
    read_run,
    record_many,
)
from openra_agent.squads.action import ACTION_VERSION, SquadAction, SquadVerb, decode, encode, same_action
from openra_agent.squads.manager import SquadManager, SquadStep
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation

SETTINGS = StepSettings(max_steps=60, ticks_per_step=10)
BATTLES_MIX = mix(1, TRAINING_SEEDS)  # one of each combination
TERRAIN_BATTLE = mix(4, TRAINING_SEEDS)[3]  # every 4th battle has terrain
JOBS = [BattleJob(scenario, seed=n) for n, scenario in enumerate([*BATTLES_MIX, TERRAIN_BATTLE])]


# module-level, so spawned worker processes can import them


def fake_client(url: str, ticks_per_step: int) -> FakeGame:
    return FakeGame(ticks_per_step)


class BrokenGame(FakeGame):
    def step(self, commands):
        if self._tick >= 50:
            raise ConnectionError("the session was lost")
        return super().step(commands)


def broken_client(url: str, ticks_per_step: int) -> FakeGame:
    return BrokenGame(ticks_per_step)


_made: dict[str, int] = {}


def flaky_client(url: str, ticks_per_step: int) -> FakeGame:
    """the first client made breaks after 5 steps; later ones work"""
    _made[url] = _made.get(url, 0) + 1
    return BrokenGame(ticks_per_step) if _made[url] == 1 else FakeGame(ticks_per_step)


def noisy_teacher() -> SquadManager:
    return SquadManager(Teacher(noise=0.5, seed=3))


teacher = functools.partial(make_agent, "teacher", 0)


def run_folder(tmp_path):
    return new_recording(load_config(overrides=[f"paths.data={tmp_path.as_posix()}"], local=False), "test")


def record(tmp_path, jobs=JOBS, make=teacher, client=fake_client, urls=("fake",), processes=False):
    folder = run_folder(tmp_path)
    results = record_many(
        folder,
        jobs,
        make,
        agent="teacher",
        urls=list(urls),
        settings=SETTINGS,
        make_client=client,
        processes=processes,
    )
    return folder, results


class Watcher:
    """plays a battle while keeping what the manager reported, to compare with the recording"""

    def __init__(self):
        self.steps: list[SquadStep] = []

    def __call__(self, step):
        self.steps.append(step)


# ---- what's stored


def test_every_squad_step_reads_back_exactly_as_it_was_played(tmp_path):
    folder = run_folder(tmp_path)
    watcher = Watcher()
    manager = SquadManager(Teacher(seed=0), on_squad_action=watcher)
    episode = Recorder(folder, "teacher").start(7, JOBS[-1], worker=2, attempt=1, agent=manager)
    env = BattleEnv(FakeGame(10), SETTINGS.max_steps, RewardWeights())
    rewards = []

    def on_battle_step(step):
        rewards.append(step.reward)
        episode.battle_step(step)

    summary = play_battle(
        env, JOBS[-1].scenario, manager, CommandsCodec(), seed=1, on_battle_step=on_battle_step
    )
    episode.finish(summary)
    assert manager.on_squad_action is watcher  # put back, and it saw every step too

    (stored,) = list(read_run(folder).episodes())
    assert stored.index == 7 and stored.worker == 2 and stored.attempt == 1 and stored.agent == "teacher"
    assert stored.scenario == JOBS[-1].scenario and stored.summary == summary and stored.seed == JOBS[-1].seed
    assert [step.reward for step in stored.steps] == rewards and len(stored.steps) == summary.steps
    played = [squad for step in stored.steps for squad in step.squads]
    assert len(played) == len(watcher.steps) > 0
    for record_, step in zip(played, watcher.steps, strict=True):
        assert record_.view == step.view and record_.view.terrain.trees  # terrain put back from the scenario
        assert (record_.squad, record_.action, record_.label, record_.commands) == (
            step.squad,
            step.action,
            step.label,
            step.commands,
        )
        assert same_action(decode(record_.action_vector), step.action)
    assert stored.steps[-1].done and stored.steps[-1].outcome == summary.outcome


def test_a_run_records_every_battle_and_lists_it(tmp_path):
    folder, results = record(tmp_path)
    recording = read_run(folder)
    assert recording.meta["formats"] == formats() == {"action": ACTION_VERSION, "objective": 1, "record": 1}
    assert sorted(line["index"] for line in recording.battles) == list(range(len(JOBS)))
    assert all(line["recorded"] and line["error"] is None for line in recording.battles)
    episodes = list(recording.episodes())
    assert [e.index for e in episodes] == list(range(len(JOBS)))
    assert [e.summary for e in episodes] == [r.summary for r in results]
    assert check_run(folder) == []


def test_noisy_actions_are_stored_with_their_clean_labels(tmp_path):
    folder, _ = record(tmp_path, jobs=JOBS[:2], make=noisy_teacher)
    squads = [
        squad for episode in read_run(folder).episodes() for step in episode.steps for squad in step.squads
    ]
    assert any(squad.action != squad.label for squad in squads)
    assert all(same_action(decode(squad.label_vector), squad.label) for squad in squads)
    assert check_run(folder) == []


def test_worker_processes_record_their_worker_ids(tmp_path):
    folder, results = record(tmp_path, urls=("fake", "fake"), processes=True)
    recording = read_run(folder)
    assert {e.worker for e in recording.episodes()} == {r.worker for r in results} <= {0, 1}
    assert {line["worker"] for line in recording.battles} == {r.worker for r in results}
    assert check_run(folder) == []


# ---- failures


def test_a_battle_that_keeps_failing_is_listed_but_not_recorded(tmp_path):
    folder, results = record(tmp_path, jobs=JOBS[:2], client=broken_client)
    assert all(r.summary is None for r in results)
    recording = read_run(folder)
    assert [line["recorded"] for line in recording.battles] == [False, False]
    assert all("session was lost" in line["error"] for line in recording.battles)
    assert list((folder / EPISODES).iterdir()) == []  # no half-written episode is left
    assert check_run(folder) == []


def test_a_retried_battle_keeps_only_its_last_attempt(tmp_path):
    _made.clear()
    folder, results = record(tmp_path, jobs=JOBS[:1], client=flaky_client)
    assert results[0].attempts == 2 and results[0].summary is not None
    (episode,) = list(read_run(folder).episodes())
    assert episode.attempt == 2 and len(episode.steps) == results[0].summary.steps
    assert [path.name for path in (folder / EPISODES).iterdir()] == ["00000"]
    assert check_run(folder) == []


def test_only_a_squad_manager_can_be_recorded(tmp_path):
    with pytest.raises(
        TypeError, match="only a SquadManager's squad actions can be recorded, not AttackNearest's"
    ):
        record(tmp_path, make=AttackNearest)
    with pytest.raises(FileNotFoundError, match="make one with new_recording"):
        record_many(
            tmp_path, JOBS, teacher, agent="t", urls=["fake"], settings=SETTINGS, make_client=fake_client
        )


def test_check_run_catches_a_vector_that_doesnt_decode_to_the_action(tmp_path):
    folder, _ = record(tmp_path, jobs=JOBS[:1])
    path = folder / EPISODES / "00000" / STEPS
    with gzip.open(path, "rt", encoding="utf-8") as file:
        lines = [json.loads(line) for line in file]
    squad = lines[0]["squads"][0]
    squad["action_vector"] = encode(SquadAction(SquadVerb.STOP))
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(line) + "\n" for line in lines)
    (problem,) = check_run(folder)
    assert problem.startswith("episode 0: step 1, squad 0: the action's vector decodes to SquadAction(verb=")


def test_check_run_catches_missing_and_unlisted_episodes(tmp_path):
    folder, _ = record(tmp_path, jobs=JOBS[:2])
    lines = (folder / BATTLES).read_text(encoding="utf-8").splitlines()
    (folder / BATTLES).write_text(
        "\n".join(line for line in lines if '"index": 0' not in line) + "\n", "utf-8"
    )
    shutil.rmtree(folder / EPISODES / "00001")
    assert check_run(folder) == [
        "battle 1 is listed as recorded but has no episode",
        "episode 0 isn't listed in battles.jsonl",
    ]


def test_a_run_from_another_action_format_is_refused(tmp_path):
    folder, _ = record(tmp_path, jobs=JOBS[:1])
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    meta["formats"]["action"] = ACTION_VERSION + 1
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="this code reads"):
        read_run(folder)


def test_recording_is_optional_and_the_recorder_goes_to_workers():
    plain = play_many(
        ["fake"], JOBS[:2], teacher, settings=SETTINGS, make_client=fake_client, processes=False
    )
    assert all(r.summary is not None for r in plain)
    with pytest.raises(TypeError, match="recorder is sent to worker processes"):
        play_many(
            ["fake"], JOBS[:1], teacher, settings=SETTINGS, make_client=fake_client, recorder=lambda: None
        )


# ---- serializing


def unit(actor_id, x=3, y=4):
    return Unit(actor_id, "e3", x, y, 0.25, 5.5, False)


def test_a_view_with_every_field_set_round_trips():
    terrain = Terrain((TreeSpec("t01", 4, 5),), ((7, 8), (7, 9)))
    view = SquadObservation(
        12,
        30,
        20,
        (unit(1),),
        (unit(9), unit(10)),
        True,
        Result.WIN,
        300,
        100,
        0.5,
        squad=2,
        own_slots=(unit(1), None, None, None, None),
        enemy_slots=(unit(9), None, None, None, None),
        remembered=(None, RememberedEnemy(unit(11, 20, 15), 6), None, None, None),
        objective=Objective(ObjectiveKind.ATTACK, 25, 12),
        terrain=terrain,
    )
    data = json.loads(json.dumps(serialize.view_data(view)))
    assert serialize.view_from(data, terrain) == view
    assert "terrain" not in data


def test_actions_and_commands_round_trip():
    command = Command(Verb.ATTACK_MOVE, 3, None, 10, 11, None, True)
    for action in (
        SquadAction(SquadVerb.ATTACK, 2, 4, 0.1, 0.9),
        CommandsAction((command,)),
        CommandsAction(),
    ):
        assert serialize.action_from(json.loads(json.dumps(serialize.action_data(action)))) == action
    with pytest.raises(TypeError, match="SquadActions and CommandsActions, not str"):
        serialize.action_data("move")


@pytest.mark.parametrize("cls", list(serialize.COVERED), ids=lambda cls: cls.__name__)
def test_the_serializer_knows_every_field(cls):
    """fails when a dataclass gains a field: add it to record/serialize.py, and raise RECORD_VERSION"""
    assert {field.name for field in dataclasses.fields(cls)} == serialize.COVERED[cls]


def test_a_plain_observation_is_covered_by_the_view_fields():
    assert {f.name for f in dataclasses.fields(Observation)} <= serialize.COVERED[SquadObservation]
