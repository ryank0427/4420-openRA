"""Step 5.1: the evaluation mix, and the eval_v1 and val_v1 suites saved from it."""

from collections import Counter

import pytest

from openra_agent.battle.units import army_cost
from openra_agent.battle.validate import problems
from openra_agent.core.config import load_config
from openra_agent.core.types import StepSettings
from openra_agent.eval import mixes
from openra_agent.eval.mixes import COMBINATIONS, EVAL_SEEDS, TRAINING_SEEDS, TUNE_SEEDS, VAL_SEEDS, mix
from openra_agent.eval.suite import Suite, load_suite, suite_problems
from openra_agent.squads.objectives import ObjectiveKind


def make_suites() -> tuple[Suite, ...]:
    """
    how eval_v1, val_v1 and tune_v1 in configs/suites/ were made; to rebuild them after changing the mix, save each with
    save_suite(suite, overwrite=True) and update their fingerprints in test_suite.py. The step settings come from
    configs/default.yaml, never a machine's local.yaml, so the suites are the same on every machine
    """
    settings = StepSettings.from_config(load_config(local=False))
    return (
        Suite(
            "eval_v1",
            mix(25, EVAL_SEEDS),
            settings.max_steps,
            settings.ticks_per_step,
            description=(
                f"the evaluation mix, seeds from {EVAL_SEEDS}: 25 each of fog or clear x enemy hunts or holds, "
                "2-5 units a side within 30% of each other's cost, light terrain in every 4th, and squad 0 "
                "attacking a cell within 3 cells of the enemy's center"
            ),
        ),
        Suite(
            "val_v1",
            mix(5, VAL_SEEDS),
            settings.max_steps,
            settings.ticks_per_step,
            description=(
                f"the evaluation mix, seeds from {VAL_SEEDS}: 5 each of fog or clear x enemy hunts or holds, with "
                "eval_v1's objective hint; only for choosing checkpoints, never for reporting results"
            ),
        ),
        Suite(
            "tune_v1",
            mix(25, TUNE_SEEDS),
            settings.max_steps,
            settings.ticks_per_step,
            description=(
                f"the evaluation mix, seeds from {TUNE_SEEDS}: 25 each of fog or clear x enemy hunts or holds; "
                "only for tuning the teacher, so eval_v1 stays unseen until the final check"
            ),
        ),
    )


def kind(scenario) -> tuple[bool, str]:
    return scenario.fog, scenario.enemy_control.value


def test_each_combination_gets_its_share_in_order_with_terrain_in_every_fourth():
    battles = mix(8, EVAL_SEEDS)
    assert [kind(b) for b in battles] == [combination for combination in COMBINATIONS for _ in range(8)]
    for start in range(0, len(battles), 8):
        terrain = [bool(b.trees or b.water) for b in battles[start : start + 8]]
        assert terrain == [False, False, False, True] * 2


def test_every_battle_is_valid_one_squad_and_balanced():
    for battle in mix(5, VAL_SEEDS):
        assert problems(battle) == []
        assert 2 <= len(battle.own) <= 5 and 2 <= len(battle.enemy) <= 5
        assert {spec.squad for spec in (*battle.own, *battle.enemy)} == {0}
        own, enemy = army_cost(s.type for s in battle.own), army_cost(s.type for s in battle.enemy)
        assert abs(enemy - own) <= 0.3 * own


def test_every_battle_has_one_attack_objective_near_the_enemy():
    for battle in mix(5, VAL_SEEDS):
        (objective,) = battle.objectives
        assert objective.kind is ObjectiveKind.ATTACK
        assert min((objective.x - u.x) ** 2 + (objective.y - u.y) ** 2 for u in battle.enemy) <= (3 + 3) ** 2


def test_the_mix_is_the_same_every_time_and_names_its_battles_by_seed():
    first, second = mix(3, EVAL_SEEDS), mix(3, EVAL_SEEDS)
    assert first == second
    assert [b.name for b in first] == [f"gen_{seed}" for seed in range(EVAL_SEEDS, EVAL_SEEDS + 12)]


def test_a_seed_that_cant_generate_is_skipped(monkeypatch):
    real = mixes.generate

    def fussy(seed, options):
        if seed % 3 == 0:
            raise ValueError("no room")
        return real(seed, options)

    monkeypatch.setattr(mixes, "generate", fussy)
    assert all(int(b.name[4:]) % 3 for b in mix(2, 30))


def test_suites_and_training_never_share_seeds():
    ranges = [(EVAL_SEEDS, VAL_SEEDS), (VAL_SEEDS, TUNE_SEEDS), (TUNE_SEEDS, TRAINING_SEEDS)]
    for suite, (low, high) in zip(make_suites(), ranges, strict=True):
        used = {int(s.name[4:]) for s in suite.scenarios}
        assert low <= min(used) and max(used) < high, suite.name  # training's seeds start at TRAINING_SEEDS


@pytest.mark.parametrize("suite", make_suites(), ids=lambda suite: suite.name)
def test_the_saved_suites_are_exactly_what_make_suites_builds(suite):
    """if this fails after a change to the generator or the mix, save the suites again, never edit them by hand"""
    saved = load_suite(suite.name)
    assert saved == suite and saved.fingerprint == suite.fingerprint and suite_problems(saved) == []


def test_eval_v1_has_25_of_each_combination_and_a_quarter_with_terrain():
    eval_suite, val_suite, tune_suite = make_suites()
    assert len(eval_suite.scenarios) == len(tune_suite.scenarios) == 100 and len(val_suite.scenarios) == 20
    assert Counter(kind(b) for b in eval_suite.scenarios) == dict.fromkeys(COMBINATIONS, 25)
    assert sum(bool(b.trees or b.water) for b in eval_suite.scenarios) == 24  # 6 of each 25
