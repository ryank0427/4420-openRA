"""Step 5.3: compare two agents' suite results, with ranges and paired results on matching battles."""

import dataclasses

import pytest

from openra_agent.battle.env import BattleSummary
from openra_agent.eval.compare import CompareError, agent_stats, compare, exact_p, paired, wilson
from openra_agent.eval.suite import SuiteResult

PRINT = "abcdef0123456789"


def summary(scenario: str, outcome: str, lost: int = 0, invalid: int = 0) -> BattleSummary:
    return BattleSummary(
        scenario, outcome, 10, 100, 0.0, 0, 0, 0, 0, 3, lost, 3 - lost, 1.0, 0, 0, 0, invalid, None, 1.0
    )


def result(
    agent, scenario, outcome, repeat=0, fog="clear", lost=0, invalid=0, fingerprint=PRINT
) -> SuiteResult:
    tags = {"fog": fog, "enemy": "hunt", "terrain": "open", "size": "3v3"}
    played = summary(scenario, outcome, lost, invalid) if outcome else None
    return SuiteResult(
        "s", fingerprint, scenario, repeat, 7, agent, tags, played, None if outcome else "lost"
    )


def side(agent: str, outcomes: list[str], **fields) -> list[SuiteResult]:
    return [result(agent, f"b{i}", outcome, **fields) for i, outcome in enumerate(outcomes)]


# ---- the statistics


@pytest.mark.parametrize(
    ("count", "battles", "low", "high"),
    [(5, 10, 0.2366, 0.7634), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0), (1, 100, 0.0018, 0.0545)],
)
def test_wilson_intervals_match_their_known_values(count, battles, low, high):
    assert wilson(count, battles) == pytest.approx((low, high), abs=1e-4)


def test_with_no_battles_the_interval_is_everything():
    assert wilson(0, 0) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("first", "second", "p"), [(0, 6, 0.03125), (6, 0, 0.03125), (2, 8, 0.109375), (5, 5, 1.0), (0, 0, 1.0)]
)
def test_the_exact_test_matches_the_binomial(first, second, p):
    assert exact_p(first, second) == pytest.approx(p)


# ---- one agent


def test_one_agents_counts_rates_losses_per_win_and_invalid_actions():
    results = [
        result("a", "b0", "win", lost=1),
        result("a", "b1", "win", lost=2, invalid=3),
        result("a", "b2", "draw"),
        result("a", "b3", "lose", invalid=1),
        result("a", "b4", None),  # failed
    ]
    stats = agent_stats(results)
    assert (stats.battles, stats.failed, stats.win.count, stats.draw.count, stats.lose.count) == (
        4,
        1,
        2,
        1,
        1,
    )
    assert stats.win.share == 0.5 and (stats.win.low, stats.win.high) == wilson(2, 4)
    assert stats.units_lost_per_win == 1.5 and stats.invalid_actions == 4


def test_with_no_wins_there_are_no_losses_per_win():
    assert agent_stats(side("a", ["lose", "draw"])).units_lost_per_win is None


def test_one_agents_results_must_be_one_agents():
    with pytest.raises(CompareError, match=r"one agent, not \['a', 'b'\]"):
        agent_stats([result("a", "b0", "win"), result("b", "b1", "win")])


# ---- pairs


def test_battles_pair_on_scenario_and_repeat_and_draws_count_in_the_ordered_test():
    baseline = side("old", ["win", "draw", "lose", "lose", "draw"])
    candidate = side("new", ["win", "win", "draw", "win", "draw"])
    pairs = paired(baseline, candidate)
    assert (pairs.pairs, pairs.better, pairs.worse, pairs.same) == (5, 3, 0, 2)
    assert (pairs.candidate_only_wins, pairs.baseline_only_wins) == (2, 0)  # the lose -> draw isn't a win
    assert pairs.table["lose"] == {"win": 1, "draw": 1, "lose": 0} and pairs.table["win"]["win"] == 1
    assert pairs.ordered_p == exact_p(3, 0) and pairs.mcnemar_p == exact_p(2, 0)


def test_a_failed_battle_or_one_the_other_didnt_play_isnt_paired():
    baseline = side("old", ["win", None, "lose"])
    candidate = side("new", ["win", "win"])
    assert paired(baseline, candidate).pairs == 1


def test_repeats_pair_with_their_own_repeat():
    baseline = [result("old", "b0", "win", repeat=0), result("old", "b0", "lose", repeat=1)]
    candidate = [result("new", "b0", "lose", repeat=1), result("new", "b0", "win", repeat=0)]
    assert paired(baseline, candidate).same == 2


# ---- compare


def test_compare_reports_both_agents_the_pairs_and_each_tag():
    baseline = side("old", ["win", "lose", "lose"]) + [result("old", "f0", "draw", fog="fog")]
    candidate = side("new", ["win", "win", "lose"]) + [result("new", "f0", "win", fog="fog")]
    comparison = compare(baseline, candidate)
    assert (comparison.suite, comparison.fingerprint) == ("s", PRINT)
    assert comparison.baseline.agent == "old" and comparison.candidate.win.count == 3
    assert (comparison.paired.better, comparison.paired.worse) == (2, 0)
    fog = comparison.by_tag["fog"]
    assert sorted(fog) == ["clear", "fog"] and fog["fog"][2].better == 1 and fog["clear"][1].battles == 3
    assert list(comparison.by_tag) == ["fog", "enemy", "terrain"]


def test_the_report_reads_as_text_and_saves_as_a_dict():
    comparison = compare(side("old", ["win", "lose"]), side("new", ["win", "win"]))
    text = comparison.text()
    assert "suite s (abcdef0123456789): old (baseline) vs new" in text
    assert "new better in 1, worse in 0, same in 1" in text and "== fog = clear" in text
    assert "old: 2 battles: win 1 (50%" in text
    assert comparison.to_dict()["paired"]["better"] == 1


def test_results_from_different_suites_are_refused():
    other = [dataclasses.replace(r, fingerprint="0000000000000000") for r in side("new", ["win"])]
    with pytest.raises(CompareError, match="different suites or settings"):
        compare(side("old", ["win"]), other)


@pytest.mark.parametrize(
    ("baseline", "candidate", "message"),
    [
        ([], side("new", ["win"]), "the baseline has no results"),
        (side("old", ["win"]), [], "the candidate has no results"),
        (
            [result("old", "b0", "win"), result("old", "b1", "win", fingerprint="1111111111111111")],
            side("new", ["win"]),
            "the baseline's results come from 2 suite fingerprints",
        ),
        (side("old", ["win"]) * 2, side("new", ["win"]), "the baseline play b0 repeat 0 twice"),
        (side("old", ["win"]), side("new", ["win"]) + side("other", ["win"])[:1], "the candidate play b0"),
        (side("old", ["win"]), [result("new", "b0", "win"), result("x", "b1", "win")], "one agent, not"),
    ],
    ids=["no baseline", "no candidate", "two fingerprints", "twice", "twice again", "two agents"],
)
def test_results_that_cant_be_compared_are_refused(baseline, candidate, message):
    with pytest.raises(CompareError, match=message):
        compare(baseline, candidate)
