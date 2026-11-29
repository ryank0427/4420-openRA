"""
a suite is a fixed set of battles saved in its own folder, so agents can be compared under identical conditions
configs/suites/<name>/ holds suite.yaml and the suite's own copy of each Scenario in scenarios/<scenario name>.yaml
suite.yaml defines max_steps and ticks_per_step for a suite + stores suite's fingerprint
fingerprint is hashed from suite settings and Scenarios to verify agents are compared after playing under the same conditions
"""

import hashlib
import json
import zlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from openra_agent.battle.env import BattleSummary
from openra_agent.battle.parallel import BattleJob, JobResult, MakeAgent, MakeClient, live_client, play_many
from openra_agent.battle.presets import SUFFIXES, PresetError, load_preset, preset_data, save_preset
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import Scenario, control_text
from openra_agent.battle.validate import NAME_PATTERN, WINDOWS_DEVICES, problems
from openra_agent.core.config import CONFIG_DIR
from openra_agent.core.types import StepSettings, step_problems

SUITES_DIR = CONFIG_DIR / "suites"
INDEX = "suite.yaml"  # location of suite settings
SCENARIOS = "scenarios"  # folder containing suite's scenarios
REQUIRED_KEYS = ("max_steps", "ticks_per_step", "fingerprint", "scenarios")
OPTIONAL_KEYS = ("name", "description")
FINGERPRINT_LENGTH = 16


class SuiteError(ValueError):
    def __init__(self, what: str, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"{what}:\n- " + "\n- ".join(problems))


@dataclass(frozen=True)
class Suite:
    """a number of Scenarios in a given order and the settings used to run them"""

    name: str
    scenarios: tuple[Scenario, ...]
    max_steps: int
    ticks_per_step: int
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenarios", tuple(self.scenarios))

    @property
    def settings(self) -> StepSettings:
        return StepSettings(self.max_steps, self.ticks_per_step)

    @property
    def fingerprint(self) -> str:
        """
        unique value for a Suite hashed from its contents
        used to compare if games played by different agents were under identical conditions (same Suite)
        """
        return fingerprint(self.scenarios, self.max_steps, self.ticks_per_step)


def fingerprint(scenarios: Iterable[Scenario], max_steps: int, ticks_per_step: int) -> str:
    content = {
        "max_steps": max_steps,
        "ticks_per_step": ticks_per_step,
        "scenarios": [preset_data(scenario) for scenario in scenarios],
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FINGERPRINT_LENGTH]


def validate_suite(suite: Suite) -> None:
    found = suite_problems(suite)
    if found:
        raise SuiteError(f"suite {suite.name!r} is invalid", found)


def suite_problems(suite: Suite) -> list[str]:
    """checks for and lists reasons a suite would cause an error"""
    found = _name_problems(suite.name)
    if not isinstance(suite.description, str):
        found.append(f"the description must be text, not {suite.description!r}")
    found += step_problems(suite.max_steps, suite.ticks_per_step)
    if not suite.scenarios:
        found.append("a suite needs at least one scenario")
    seen: dict[str, str] = {}
    for index, scenario in enumerate(suite.scenarios):
        if not isinstance(scenario, Scenario):
            found.append(f"scenarios[{index}] must be a Scenario, not {scenario!r}")
            continue
        found += [f"scenario {scenario.name!r}: {problem}" for problem in problems(scenario)]
        if not isinstance(scenario.name, str):
            continue
        key = scenario.name.lower()
        other = seen.get(key)
        if other is None:
            seen[key] = scenario.name
        elif other == scenario.name:
            found.append(f"scenario {scenario.name!r} is in the suite twice")
        else:
            found.append(
                f"scenarios {other!r} and {scenario.name!r} differ only in case, so they would share a file"
            )
    return found


def suite_path(name_or_path: str | Path) -> Path:
    """name refers to the name of a folder in config/suites"""
    if isinstance(name_or_path, Path):
        return name_or_path
    if not isinstance(name_or_path, str) or _name_problems(name_or_path):
        raise ValueError(f"{name_or_path!r} is not the name of a suite; pass a Path for a folder elsewhere")
    return SUITES_DIR / name_or_path


def suite_names() -> list[str]:
    if not SUITES_DIR.is_dir():
        return []
    return sorted(path.name for path in SUITES_DIR.iterdir() if (path / INDEX).is_file())


def save_suite(suite: Suite, name_or_path: str | Path | None = None, *, overwrite: bool = False) -> Path:
    validate_suite(suite)
    folder = suite_path(suite.name if name_or_path is None else name_or_path)
    if folder.exists():
        if not folder.is_dir():
            raise NotADirectoryError(f"{folder} is a file, not a suite's folder")
        if not overwrite:
            raise FileExistsError(f"{folder} already exists; pass overwrite=True to replace the suite in it")
        _remove_suite_files(folder)
    for scenario in suite.scenarios:
        save_preset(scenario, folder / SCENARIOS / f"{scenario.name}.yaml")
    data: dict = {"name": suite.name}
    if suite.description:
        data["description"] = suite.description
    data |= {
        "max_steps": suite.max_steps,
        "ticks_per_step": suite.ticks_per_step,
        "fingerprint": suite.fingerprint,
        "scenarios": [scenario.name for scenario in suite.scenarios],
    }
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True, width=100)
    (folder / INDEX).write_text(text, encoding="utf-8", newline="\n")
    return folder


def load_suite(name_or_path: str | Path) -> Suite:
    folder = suite_path(name_or_path)
    index = folder / INDEX
    if not index.is_file():
        raise FileNotFoundError(
            f"no suite in {folder}: it has no {INDEX} "
            f"(suites in {SUITES_DIR}: {', '.join(suite_names()) or 'none'})"
        )
    what = f"bad suite {folder}"
    try:
        data = yaml.safe_load(index.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise SuiteError(what, [f"{INDEX} isn't valid YAML: {error}"]) from None
    if not isinstance(data, dict):
        raise SuiteError(what, [f"{INDEX} must hold a mapping of keys such as max_steps and scenarios"])

    found = [f"unknown key {key!r}" for key in data if key not in (*REQUIRED_KEYS, *OPTIONAL_KEYS)]
    found += [f"missing key {key!r}" for key in REQUIRED_KEYS if key not in data]
    if not isinstance(data.get("fingerprint", ""), str):
        found.append("the fingerprint must be text")
    scenarios, scenario_problems = _scenarios(folder / SCENARIOS, data.get("scenarios", []))
    found += scenario_problems
    if found:
        raise SuiteError(what, found)

    suite = Suite(
        name=data.get("name", folder.name),
        scenarios=scenarios,
        max_steps=data["max_steps"],
        ticks_per_step=data["ticks_per_step"],
        description=data.get("description", ""),
    )
    found = suite_problems(suite)
    if suite.fingerprint != data["fingerprint"]:
        found.append(
            f"its battles or settings changed after it was saved (fingerprint {data['fingerprint']}, "
            f"now {suite.fingerprint}): save it again, or as a new suite"
        )
    if found:
        raise SuiteError(what, found)
    return suite


@dataclass(frozen=True)
class SuiteResult:
    suite: str
    fingerprint: str
    scenario: str
    repeat: int
    seed: int
    agent: str
    tags: dict[str, str]
    summary: BattleSummary | None
    error: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["summary"] = self.summary.to_dict() if self.summary is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "SuiteResult":
        summary = data["summary"]
        return cls(**{**data, "summary": BattleSummary(**summary) if summary is not None else None})


def battle_tags(scenario: Scenario) -> dict[str, str]:
    return {
        "fog": "fog" if scenario.fog else "clear",
        "enemy": control_text(scenario.enemy_control, scenario.bot),
        "terrain": "terrain" if scenario.trees or scenario.water else "open",
        "size": f"{len(scenario.own)}v{len(scenario.enemy)}",
    }


def battle_seed(fingerprint: str, scenario: str, repeat: int) -> int:
    return zlib.crc32(f"{fingerprint}/{scenario}/{repeat}".encode()) & 0x7FFFFFFF


def play_suite(
    suite: Suite,
    make_agent: MakeAgent,
    repeats: int, # number of times each scenario is played
    *,
    agent: str,
    urls: Sequence[str],
    weights: RewardWeights | None = None,
    make_client: MakeClient = live_client,
    processes: bool = True,
    on_result: Callable[[SuiteResult], None] | None = None,
) -> list[SuiteResult]:
    validate_suite(suite)
    if not (_whole(repeats) and repeats >= 1):
        raise ValueError(f"repeats must be a whole number of at least 1, not {repeats!r}")
    fingerprint = suite.fingerprint
    plays = [(scenario, repeat) for repeat in range(repeats) for scenario in suite.scenarios]
    tags = {scenario.name: battle_tags(scenario) for scenario in suite.scenarios}

    def result(played: JobResult) -> SuiteResult:
        scenario, repeat = plays[played.index]
        return SuiteResult(
            suite.name,
            fingerprint,
            scenario.name,
            repeat,
            played.job.seed,
            agent,
            tags[scenario.name],
            played.summary,
            played.error,
        )

    played = play_many(
        urls,
        [BattleJob(scenario, battle_seed(fingerprint, scenario.name, repeat)) for scenario, repeat in plays],
        make_agent,
        settings=suite.settings,
        weights=weights,
        make_client=make_client,
        processes=processes,
        on_result=None if on_result is None else (lambda one: on_result(result(one))),
    )
    return [result(one) for one in played]


def save_results(results: Iterable[SuiteResult], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(result.to_dict(), sort_keys=True) + "\n" for result in results]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path


def load_results(path: Path) -> list[SuiteResult]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [SuiteResult.from_dict(json.loads(line)) for line in lines if line.strip()]


def _scenarios(folder: Path, listed: object) -> tuple[list[Scenario], list[str]]:
    if not isinstance(listed, list):
        return [], ["scenarios must be a list of scenario names, in the order they're played"]
    scenarios, found, names = [], [], set()
    for index, name in enumerate(listed):
        if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
            found.append(f"scenarios[{index}] {name!r} is not a scenario name")
            continue
        if name in names:
            found.append(f"scenario {name!r} is listed twice")
            continue
        names.add(name)
        where = f"{SCENARIOS}/{name}.yaml"
        path = folder / f"{name}.yaml"
        if not path.is_file():
            found.append(f"{where} is missing")
            continue
        try:
            scenario = load_preset(path)
        except PresetError as error:
            found += [f"{where}: {problem}" for problem in error.problems]
            continue
        if scenario.name != name:
            found.append(
                f"{where} holds scenario {scenario.name!r}; a scenario's file must be named after it"
            )
            continue
        scenarios.append(scenario)
    if folder.is_dir():
        expected = {f"{name}.yaml" for name in names}
        found += [
            f"{SCENARIOS}/{path.name} is not listed in {INDEX}"
            for path in sorted(folder.iterdir(), key=lambda path: path.name)
            if path.suffix in SUFFIXES and path.name not in expected
        ]
    return scenarios, found


def _remove_suite_files(folder: Path) -> None:
    """removes only what save_suite writes, so overwriting the wrong folder can't empty it"""
    (folder / INDEX).unlink(missing_ok=True)
    scenarios = folder / SCENARIOS
    if scenarios.is_dir():
        for path in scenarios.iterdir():
            if path.suffix in SUFFIXES and path.is_file():
                path.unlink()


def _name_problems(name: object) -> list[str]:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        return [f"the suite's name {name!r} cannot be used for a folder name"]
    if name.lower() in WINDOWS_DEVICES:
        return [f"the suite's name {name!r} cannot be used for a folder name on windows"]
    return []


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
