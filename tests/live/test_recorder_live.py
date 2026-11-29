"""
Step 8.1 on the real server: the teacher's battles are recorded on 2 sessions at once, read back, and every stored
action decodes to the action that was played
"""

import functools

import pytest
from support import TICKS, server_url

from openra_agent.agents import make_agent
from openra_agent.battle.parallel import BattleJob
from openra_agent.core.config import load_config
from openra_agent.core.types import StepSettings
from openra_agent.eval.suite import load_suite
from openra_agent.record.recorder import check_run, new_recording, read_run, record_many
from openra_agent.squads.action import SquadAction

pytestmark = pytest.mark.live

WORKERS = 2  # the default pool runs 2 sessions


def test_the_teachers_battles_are_recorded_and_read_back(tmp_path):
    val = load_suite("val_v1")
    # with seed 1, gen_200010 loses sight of an enemy for 28 steps; most fogged battles never do
    fog = next(s for s in val.scenarios if s.name == "gen_200010")
    clear = next(s for s in val.scenarios if not s.fog)
    folder = new_recording(load_config(overrides=[f"paths.data={tmp_path.as_posix()}"], local=False), "live")
    results = record_many(
        folder,
        [BattleJob(fog, seed=1), BattleJob(clear, seed=2)],
        functools.partial(make_agent, "teacher", 0),
        agent="teacher",
        urls=[server_url()] * WORKERS,
        settings=StepSettings(500, TICKS),
    )
    assert all(r.error is None for r in results), [r.error for r in results]
    assert check_run(folder) == []

    episodes = list(read_run(folder).episodes())
    assert [e.index for e in episodes] == [0, 1] and {e.worker for e in episodes} <= set(range(WORKERS))
    for episode, result in zip(episodes, results, strict=True):
        print(f"{episode.scenario.name}: {episode.summary.outcome} in {len(episode.steps)} steps")
        assert episode.summary == result.summary and len(episode.steps) == result.summary.steps
        squads = [squad for step in episode.steps for squad in step.squads]
        assert squads and all(isinstance(squad.action, SquadAction) for squad in squads)
        assert all(squad.view.objective.has_position for squad in squads)  # val_v1's objective hint
    # an enemy out of sight is remembered in the recording
    fogged = [squad.view for step in episodes[0].steps for squad in step.squads]
    assert any(any(view.remembered) for view in fogged)
