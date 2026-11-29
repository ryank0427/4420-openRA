"""
compares 2 agents that played the same suite and pairs matching battles
ordered test counts pairs where one agent did better (win > draw > lose)
McNemar test counts pairs only one agent won
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from openra_agent.eval.suite import SuiteResult

OUTCOMES = ("win", "draw", "lose")
RANK = {"win": 2, "draw": 1, "lose": 0}
SPLIT_TAGS = ("fog", "enemy", "terrain")
Z = 1.959964  # 95%


class CompareError(ValueError):
    """the two sets of results can't be compared"""


@dataclass(frozen=True)
class Rate:
    count: int
    battles: int
    low: float
    high: float

    @property
    def share(self) -> float:
        return self.count / self.battles if self.battles else 0.0


@dataclass(frozen=True)
class AgentStats:
    agent: str
    battles: int
    failed: int
    win: Rate
    draw: Rate
    lose: Rate
    units_lost_per_win: float | None
    invalid_actions: int


@dataclass(frozen=True)
class Paired:
    pairs: int
    table: dict[str, dict[str, int]]  # baseline outcome: {candidate outcome: pairs}
    better: int
    worse: int
    same: int
    ordered_p: float
    candidate_only_wins: int
    baseline_only_wins: int
    mcnemar_p: float


@dataclass(frozen=True)
class Comparison:
    suite: str
    fingerprint: str
    baseline: AgentStats
    candidate: AgentStats
    paired: Paired
    by_tag: dict[
        str, dict[str, tuple[AgentStats, AgentStats, Paired]]  # tag: {value: (baseline, candidate, paired)}
    ]

    def to_dict(self) -> dict:
        return asdict(self)

    def text(self) -> str:
        lines = [
            f"suite {self.suite} ({self.fingerprint}): {self.baseline.agent} (baseline) vs {self.candidate.agent}"
        ]
        lines += _section("all battles", self.baseline, self.candidate, self.paired, table=True)
        for tag, values in self.by_tag.items():
            for value, (baseline, candidate, paired) in values.items():
                lines += _section(f"{tag} = {value}", baseline, candidate, paired, table=False)
        return "\n".join(lines)


def wilson(count: int, battles: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval"""
    if battles == 0:
        return 0.0, 1.0
    p = count / battles
    center = (p + z * z / (2 * battles)) / (1 + z * z / battles)
    half = z * math.sqrt(p * (1 - p) / battles + z * z / (4 * battles * battles)) / (1 + z * z / battles)
    return max(0.0, center - half), min(1.0, center + half)


def exact_p(first: int, second: int) -> float:
    n = first + second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(first, second) + 1)) / 2**n
    return min(1.0, 2 * tail)


def agent_stats(results: Sequence[SuiteResult]) -> AgentStats:
    agents = {result.agent for result in results}
    if len(agents) != 1:
        raise CompareError(f"results must come from one agent, not {sorted(agents) or 'none'}")
    played = [result.summary for result in results if result.summary is not None]
    counts = {outcome: sum(summary.outcome == outcome for summary in played) for outcome in OUTCOMES}
    wins = [summary for summary in played if summary.outcome == "win"]
    return AgentStats(
        agent=agents.pop(),
        battles=len(played),
        failed=len(results) - len(played),
        **{
            outcome: Rate(counts[outcome], len(played), *wilson(counts[outcome], len(played)))
            for outcome in OUTCOMES
        },
        units_lost_per_win=round(sum(s.own_units_lost for s in wins) / len(wins), 3) if wins else None,
        invalid_actions=sum(summary.invalid_actions for summary in played),
    )


def paired(baseline: Sequence[SuiteResult], candidate: Sequence[SuiteResult]) -> Paired:
    first, second = _by_battle(baseline), _by_battle(candidate)
    keys = [key for key in first if key in second and first[key].summary and second[key].summary]
    table = {a: dict.fromkeys(OUTCOMES, 0) for a in OUTCOMES}
    better = worse = candidate_only = baseline_only = 0
    for key in keys:
        a, b = first[key].summary.outcome, second[key].summary.outcome  # type: ignore[union-attr]
        table[a][b] += 1
        better += RANK[b] > RANK[a]
        worse += RANK[b] < RANK[a]
        candidate_only += b == "win" and a != "win"
        baseline_only += a == "win" and b != "win"
    return Paired(
        pairs=len(keys),
        table=table,
        better=better,
        worse=worse,
        same=len(keys) - better - worse,
        ordered_p=exact_p(better, worse),
        candidate_only_wins=candidate_only,
        baseline_only_wins=baseline_only,
        mcnemar_p=exact_p(candidate_only, baseline_only),
    )


def compare(baseline: Sequence[SuiteResult], candidate: Sequence[SuiteResult]) -> Comparison:
    for side, results in (("baseline", baseline), ("candidate", candidate)):
        if not results:
            raise CompareError(f"the {side} has no results")
        prints = {result.fingerprint for result in results}
        if len(prints) != 1:
            raise CompareError(
                f"the {side}'s results come from {len(prints)} suite fingerprints: {sorted(prints)}"
            )
        _by_battle(results, side)
    if baseline[0].fingerprint != candidate[0].fingerprint:
        raise CompareError(
            f"the results come from different suites or settings: {baseline[0].suite} {baseline[0].fingerprint} and "
            f"{candidate[0].suite} {candidate[0].fingerprint}; play both on the same suite"
        )
    by_tag: dict[str, dict[str, tuple[AgentStats, AgentStats, Paired]]] = {}
    for tag in SPLIT_TAGS:
        values = sorted({result.tags.get(tag) for result in baseline} - {None})
        by_tag[tag] = {}
        for value in values:
            first = [r for r in baseline if r.tags.get(tag) == value]
            second = [r for r in candidate if r.tags.get(tag) == value]
            if first and second:
                by_tag[tag][value] = (agent_stats(first), agent_stats(second), paired(first, second))
    return Comparison(
        suite=baseline[0].suite,
        fingerprint=baseline[0].fingerprint,
        baseline=agent_stats(baseline),
        candidate=agent_stats(candidate),
        paired=paired(baseline, candidate),
        by_tag=by_tag,
    )


def stats_text(stats: AgentStats) -> str:
    rates = ", ".join(_rate(name, getattr(stats, name)) for name in OUTCOMES)
    lost = "-" if stats.units_lost_per_win is None else f"{stats.units_lost_per_win:g}"
    failed = f", {stats.failed} failed" if stats.failed else ""
    return (
        f"{stats.agent}: {stats.battles} battles{failed}: {rates}; units lost per win {lost}; "
        f"invalid actions {stats.invalid_actions}"
    )


def _by_battle(results: Sequence[SuiteResult], side: str = "") -> dict[tuple[str, int], SuiteResult]:
    found: dict[tuple[str, int], SuiteResult] = {}
    for result in results:
        key = (result.scenario, result.repeat)
        if key in found:
            raise CompareError(f"the {side or 'results'} play {key[0]} repeat {key[1]} twice")
        found[key] = result
    return found


def _rate(name: str, rate: Rate) -> str:
    return f"{name} {rate.count} ({rate.share:.0%}, {rate.low:.0%}-{rate.high:.0%})"


def _section(
    title: str, baseline: AgentStats, candidate: AgentStats, pairs: Paired, table: bool
) -> list[str]:
    lines = ["", f"== {title}", "  " + stats_text(baseline), "  " + stats_text(candidate)]
    lines.append(
        f"  paired ({pairs.pairs}): {candidate.agent} better in {pairs.better}, worse in {pairs.worse}, "
        f"same in {pairs.same} (p = {pairs.ordered_p:.3g}); wins only one agent got: {candidate.agent} "
        f"{pairs.candidate_only_wins}, {baseline.agent} {pairs.baseline_only_wins} (McNemar p = {pairs.mcnemar_p:.3g})"
    )
    if table:
        lines.append(f"  rows: {baseline.agent}, columns: {candidate.agent}")
        lines.append("  " + " " * 6 + "".join(f"{outcome:>6}" for outcome in OUTCOMES))
        for a in OUTCOMES:
            lines.append(f"  {a:<6}" + "".join(f"{pairs.table[a][b]:>6}" for b in OUTCOMES))
    return lines
