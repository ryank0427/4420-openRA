"""C23: a trained checkpoint plays as a squad agent; tested with a stand-in policy, and for train/play input parity."""

import argparse
import functools

import pytest
from fake_game import FakeGame

from openra_agent.agents import agent_name, make_agent
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.parallel import BattleJob
from openra_agent.battle.rewards import RewardWeights
from openra_agent.core.config import load_config
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.types import Observation, StepSettings
from openra_agent.eval.mixes import TRAINING_SEEDS, mix
from openra_agent.policies.agent import VLAAgent, checkpoint_label, checkpoint_path
from openra_agent.record.recorder import new_recording, read_run, record_many
from openra_agent.render.inputs import SquadInputs
from openra_agent.render.state_vector import STATE_SIZE
from openra_agent.squads.action import SquadAction, SquadVerb, encode
from openra_agent.squads.manager import SquadManager, SquadStep

ATTACK = SquadAction(SquadVerb.ATTACK, target=0)


class StandIn:
    """a policy that always answers the same vector, keeping what it was shown"""

    def __init__(self, action: SquadAction = ATTACK) -> None:
        self.vector = encode(action)
        self.seen: list[SquadInputs] = []

    def decide(self, inputs: SquadInputs) -> list[float]:
        self.seen.append(inputs)
        return self.vector


def checkpoint(tmp_path):
    """a folder laid out like oa train's checkpoints"""
    folder = (
        tmp_path
        / "train"
        / "20261129-224740_full_v1"
        / "lerobot"
        / "checkpoints"
        / "010000"
        / "pretrained_model"
    )
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    return folder


def test_a_stand_in_policy_plays_whole_battles_through_the_manager():
    policy = StandIn()
    steps: list[SquadStep] = []
    manager = SquadManager(VLAAgent(policy), skip_repeats=True, on_squad_action=steps.append)
    summary = play_battle(
        BattleEnv(FakeGame(), 200, RewardWeights()), mix(1, TRAINING_SEEDS)[0], manager, CommandsCodec()
    )
    assert (
        summary.outcome in ("win", "lose", "draw") and summary.invalid_actions == 0 and manager.dropped == []
    )
    assert steps and all(step.action == ATTACK for step in steps)
    assert len(policy.seen) == len(steps)
    first = policy.seen[0]
    assert len(first.state) == STATE_SIZE and first.instruction == "Attack the enemy at the objective marker."
    assert sum(bool(step.commands) for step in steps) < len(
        steps
    )  # the standing attack isn't re-sent every step


def test_the_agent_needs_a_squad_view():
    with pytest.raises(TypeError, match="wrap it in SquadManager"):
        VLAAgent(StandIn()).act(Observation(1, 40, 30, (), ()), None)


def test_checkpoint_names_resolve_to_a_pretrained_model_folder(tmp_path):
    folder = checkpoint(tmp_path)
    assert checkpoint_path(f"vla:{folder}") == folder
    assert checkpoint_path(f"vla:{folder.parent}") == folder  # the step folder works too
    with pytest.raises(ValueError, match="isn't a checkpoint"):
        checkpoint_path(f"vla:{tmp_path / 'nothing'}")
    assert checkpoint_label(f"vla:{folder}") == "vla-full_v1-10000"
    assert checkpoint_label(f"vla:{tmp_path / 'mine' / 'pretrained_model'}") == "vla-mine"


def test_agent_names_on_the_command_line(tmp_path):
    assert agent_name("teacher") == "teacher"
    folder = checkpoint(tmp_path)
    assert agent_name(f"vla:{folder.parent}") == f"vla:{folder}"
    for bad in ("nobody", f"vla:{tmp_path / 'missing'}"):
        with pytest.raises(argparse.ArgumentTypeError):
            agent_name(bad)
    with pytest.raises(ValueError, match="or vla:<checkpoint>"):
        make_agent("nobody")


# ---- what the model sees in play is what it trained on (needs the vla extra)


def test_play_inputs_are_exactly_the_training_datasets_tensors(tmp_path):
    pytest.importorskip("lerobot")
    torch = pytest.importorskip("torch")
    from lerobot.datasets import LeRobotDataset

    from openra_agent.policies.agent import input_tensors
    from openra_agent.policies.export import MAP_IMAGE, STATE, TACTICAL_IMAGE, export
    from openra_agent.render.inputs import squad_inputs

    run = new_recording(load_config(overrides=[f"paths.data={tmp_path.as_posix()}"], local=False), "parity")
    record_many(
        run,
        [BattleJob(mix(1, TRAINING_SEEDS)[3], seed=0)],
        functools.partial(make_agent, "teacher", 0),
        agent="teacher",
        urls=["fake"],
        settings=StepSettings(20, 10),
        make_client=lambda url, ticks: FakeGame(ticks),
        processes=False,
    )
    export([run], tmp_path / "dataset", "parity")
    dataset = LeRobotDataset("local/parity", root=tmp_path / "dataset")
    views = [
        squad.view for episode in read_run(run).episodes() for step in episode.steps for squad in step.squads
    ]
    assert len(views) == len(dataset)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        played = input_tensors(squad_inputs(views[index]))
        item = dataset[index]
        for key in (MAP_IMAGE, TACTICAL_IMAGE, STATE):
            assert played[key].dtype == item[key].dtype and torch.equal(played[key][0], item[key]), (
                index,
                key,
            )
        assert played["task"] == [item["task"]]
