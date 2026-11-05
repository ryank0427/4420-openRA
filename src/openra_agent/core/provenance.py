"""records all data about a run to meta.json when it begins"""

import hashlib
import json
import platform
import socket
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openra_agent import __version__
from openra_agent.core.config import REPO_ROOT, Config, server_image

META_VERSION = 2


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def collect_meta(
    config: Config, formats: Mapping[str, int] | None = None, server_pool: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "meta_version": META_VERSION,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "machine": config.get("machine.name"),
        "git": git_state(),
        "server_image": server_pool["image"] if server_pool else server_image(config),
        "server_pool": dict(server_pool) if server_pool else None,
        "formats": dict(formats or {}),
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "uv_lock_sha256": _text_sha256(REPO_ROOT / "uv.lock"),
        "command": list(sys.argv),
        "config_sources": list(config.sources),
        "config": config.values,
    }


def start_run(
    config: Config,
    name: str,
    formats: Mapping[str, int] | None = None,
    server_pool: Mapping[str, Any] | None = None,
) -> Path:
    runs = config.path("paths.data") / "runs"
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    directory = runs / f"{stamp}_{name}"
    suffix = 1
    while directory.exists():
        suffix += 1
        directory = runs / f"{stamp}_{name}_{suffix}"
    directory.mkdir(parents=True)
    write_meta(directory, collect_meta(config, formats, server_pool))
    return directory


def write_meta(directory: Path, meta: Mapping[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "meta.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _text_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
