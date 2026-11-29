"""
a summary of one or more recorded runs, to catch a bad mix or a NO_OP-heavy dataset before training on it
"""

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openra_agent.eval.mixes import COMBINATIONS
from openra_agent.eval.suite import battle_tags
from openra_agent.record.recorder import read_run
from openra_agent.squads.action import SquadAction, SquadVerb

TAGS = ("fog", "enemy", "terrain", "size")
NO_OP_WARNING = 0.5  # warn if more than this share of labels are NO_OP
COMBINATION_WARNING = 0.15  # warn if a fog x enemy combination has less than this share of battles
ERRORS_SHOWN = 3


@dataclass
class RecordingStats:
    runs: list[str] = field(default_factory=list)
    battles: int = 0  # recorded
    failed: int = 0
    errors: list[str] = field(default_factory=list)  # the first few
    outcomes: Counter = field(default_factory=Counter)
    by_tag: dict[str, dict[str, Counter]] = field(default_factory=dict)  # tag -> value -> outcomes
    combinations: Counter = field(default_factory=Counter)  # "fog/hold" -> battles
    lengths: list[int] = field(default_factory=list)  # steps per battle
    squad_steps: int = 0
    label_verbs: Counter = field(default_factory=Counter)
    action_verbs: Counter = field(default_factory=Counter)
    held: int = 0  # squad-steps that played NO_OP while the label holds an order: the standing order kept
    noisy: int = 0  # other squad-steps whose action played isn't the label: noise
    remembered: int = 0  # squad-steps with an enemy remembered out of sight

    def warnings(self) -> list[str]:
        found = []
        if self.failed:
            found.append(f"{self.failed} battles failed and weren't recorded")
        no_op = _share(self.label_verbs[SquadVerb.NO_OP.name], self.squad_steps)
        if no_op > NO_OP_WARNING:
            found.append(f"{no_op:.0%} of labels are NO_OP (more than {NO_OP_WARNING:.0%})")
        expected = {f"{'fog' if fog else 'clear'}/{control}" for fog, control in COMBINATIONS}
        for name in sorted(expected | set(self.combinations)):
            share = _share(self.combinations[name], self.battles)
            if self.battles and share < COMBINATION_WARNING:
                found.append(f"{name} has only {share:.0%} of the battles")
        return found

    def text(self) -> str:
        lines = [f"runs: {', '.join(self.runs)}"]
        lines.append(f"battles: {self.battles} recorded, {self.failed} failed")
        lines += [f"  {error}" for error in self.errors]
        if not self.battles:
            return "\n".join(lines)
        lines.append(f"outcomes: {_counts(self.outcomes, self.battles)}")
        for tag in TAGS:
            for value, outcomes in sorted(self.by_tag.get(tag, {}).items()):
                total = sum(outcomes.values())
                lines.append(f"  {tag} = {value}: {total} battles, {_counts(outcomes, total)}")
        median = statistics.median(self.lengths)
        lines.append(f"steps per battle: mean {statistics.fmean(self.lengths):.1f}, median {median:g}")
        lines.append(f"squad-steps: {self.squad_steps}")
        lines.append(f"labels by verb: {_counts(self.label_verbs, self.squad_steps)}")
        lines.append(f"actions played by verb: {_counts(self.action_verbs, self.squad_steps)}")
        lines.append(
            f"standing orders held (NO_OP played, the order labelled): {_count(self.held, self.squad_steps)}"
        )
        lines.append(
            f"noisy (any other action played that isn't the label): {_count(self.noisy, self.squad_steps)}"
        )
        lines.append(f"an enemy remembered out of sight: {_count(self.remembered, self.squad_steps)}")
        warnings = self.warnings()
        lines.append("warnings: " + ("none" if not warnings else ""))
        lines += [f"  {warning}" for warning in warnings]
        return "\n".join(lines)


def battle_stats(folders: Sequence[Path]) -> RecordingStats:
    stats = RecordingStats()
    for folder in folders:
        recording = read_run(folder)
        stats.runs.append(folder.name)
        for line in recording.battles:
            if not line["recorded"]:
                stats.failed += 1
                if len(stats.errors) < ERRORS_SHOWN:
                    stats.errors.append(f"{line['scenario']}: {line['error']}")
        for episode in recording.episodes():
            _add(stats, episode)
    return stats


def _add(stats: RecordingStats, episode) -> None:
    outcome = episode.summary.outcome
    stats.battles += 1
    stats.outcomes[outcome] += 1
    tags = battle_tags(episode.scenario)
    for tag in TAGS:
        stats.by_tag.setdefault(tag, {}).setdefault(tags[tag], Counter())[outcome] += 1
    stats.combinations[f"{tags['fog']}/{tags['enemy']}"] += 1
    stats.lengths.append(len(episode.steps))
    for step in episode.steps:
        for squad in step.squads:
            stats.squad_steps += 1
            stats.label_verbs[_verb(squad.label)] += 1
            stats.action_verbs[_verb(squad.action)] += 1
            if squad.action != squad.label:
                if _verb(squad.action) == SquadVerb.NO_OP.name and _verb(squad.label) != SquadVerb.NO_OP.name:
                    stats.held += 1  # a noisy step that happened to play NO_OP is counted here too
                else:
                    stats.noisy += 1
            stats.remembered += any(squad.view.remembered)


def _verb(action) -> str:
    return action.verb.name if isinstance(action, SquadAction) else "COMMANDS"


def _share(count: int, total: int) -> float:
    return count / total if total else 0.0


def _count(count: int, total: int) -> str:
    return f"{count} ({_share(count, total):.0%})"


def _counts(counter: Counter, total: int) -> str:
    return ", ".join(f"{name} {_count(count, total)}" for name, count in counter.most_common())
