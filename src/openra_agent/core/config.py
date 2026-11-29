"""
sets project config based on machine
paste the contents of the file matching your machine in config/machines to config/local.yaml
"""

import copy
import os
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "configs"


class ConfigError(ValueError):
    """incompatible or unrecognized config file"""


@dataclass(frozen=True)
class Config:
    values: dict[str, Any]
    sources: list[str]

    def get(self, key: str) -> Any:
        node: Any = self.values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(key)
            node = node[part]
        return node

    def path(self, key: str) -> Path:
        return REPO_ROOT / os.path.expandvars(os.path.expanduser(str(self.get(key))))


def machine_architecture() -> str:
    machine = platform.machine().lower()
    return {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)


def server_image(config: Config, architecture: str | None = None) -> str | None:
    return config.get("server.image") or config.get("server.images").get(
        architecture or machine_architecture()
    )


def load_config(
    config_files: Sequence[str | Path] = (),
    overrides: Sequence[str] = (),
    config_dir: Path = CONFIG_DIR,
    local: bool = True, # False uses default.yaml instead, used for battle config when running suites
) -> Config:
    default = config_dir / "default.yaml"
    values = _read_yaml(default)
    sources = [str(default)]

    local_file = config_dir / "local.yaml"
    for layer in ([local_file] if local and local_file.exists() else []) + [Path(f) for f in config_files]:
        _merge(values, _read_yaml(layer), where=str(layer))
        sources.append(str(layer))

    for override in overrides:
        key, value = parse_override(override)
        _merge(values, _nest(key, value), where=f"--set {override}")
        sources.append(f"--set {override}")

    return Config(values, sources)


def parse_override(text: str) -> tuple[str, Any]:
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"--set {text}: expected key=value")
    try:
        value = yaml.safe_load(raw) if raw.strip() else None
    except yaml.YAMLError as error:
        raise ConfigError(f"--set {text}: can't read the value: {error}") from None
    return key.strip(), value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: invalid YAML: {error}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping of keys")
    return data


def _nest(dotted_key: str, value: Any) -> dict[str, Any]:
    nested: Any = value
    for part in reversed(dotted_key.split(".")):
        nested = {part: nested}
    return nested


def _merge(base: dict[str, Any], overlay: dict[str, Any], where: str, prefix: str = "") -> None:
    for key, value in overlay.items():
        name = f"{prefix}{key}"
        if key not in base:
            raise ConfigError(f"{where}: unknown key '{name}' (every key must exist in default.yaml)")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{where}: '{name}' is a section; set the keys inside it instead")
            _merge(base[key], value, where, prefix=f"{name}.")
        elif isinstance(value, dict):
            raise ConfigError(f"{where}: '{name}' is a single value, not a section")
        else:
            base[key] = copy.deepcopy(value)
