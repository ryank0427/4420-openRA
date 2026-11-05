"""
not built yet
allows using prebuilt specific battle scenarios for more focused training
"""

from pathlib import Path

from openra_agent.battle.scenario import Scenario
from openra_agent.core.config import CONFIG_DIR

PRESETS_DIR = CONFIG_DIR / "scenarios"


def load_preset(name_or_path: str | Path) -> Scenario:
    raise NotImplementedError("Not built yet")


def save_preset(scenario: Scenario, path: str | Path, description: str = "") -> Path:
    raise NotImplementedError("Not built yet")
