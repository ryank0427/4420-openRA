"""
builds server and applies patches
"""

import hashlib
import logging
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from openra_agent.core.config import REPO_ROOT, machine_architecture

log = logging.getLogger(__name__)

SERVER_DIR = REPO_ROOT / "server"
ENGINE_PATCHES_DIR = SERVER_DIR / "patches" / "openra"


@dataclass(frozen=True)
class Pins:
    openra_rl_repo: str
    openra_rl_commit: str
    openra_repo: str
    openra_commit: str


def load_pins(path: Path = SERVER_DIR / "pins.yaml") -> Pins:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    pins = Pins(
        openra_rl_repo=data["openra_rl"]["repo"],
        openra_rl_commit=data["openra_rl"]["commit"],
        openra_repo=data["openra"]["repo"],
        openra_commit=data["openra"]["commit"],
    )
    for commit in (pins.openra_rl_commit, pins.openra_commit):
        if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
            raise ValueError(f"{path}: pins must be full 40-character commit hashes, got {commit!r}")
    return pins


def patch_files(directory: Path = SERVER_DIR / "patches") -> list[Path]:
    return sorted(directory.glob("*.patch"))


def patches_hash(patches: list[Path]) -> str:
    digest = hashlib.sha256()
    for patch in patches:
        digest.update(patch.name.encode() + b"\0" + patch.read_bytes() + b"\0")
    return digest.hexdigest()


def all_patches_hash() -> str:
    return patches_hash(patch_files() + patch_files(ENGINE_PATCHES_DIR))


def default_platform() -> str:
    return f"linux/{machine_architecture()}"


def image_tag(repository: str, pins: Pins, patches: list[Path], platform: str = "linux/amd64") -> str:
    architecture = platform.removeprefix("linux/")
    suffix = "" if architecture == "amd64" else f"-{architecture}"
    return f"{repository}:{pins.openra_rl_commit[:8]}-{pins.openra_commit[:8]}-p{patches_hash(patches)[:8]}{suffix}"


def prepare_source(work_dir: Path, pins: Pins, patches: list[Path], engine_patches: list[Path]) -> Path:
    source = work_dir / "openra-rl"
    if source.exists():
        shutil.rmtree(source, onexc=_make_writable_and_retry)
    source.mkdir(parents=True)
    git = ["git", "-c", "core.autocrlf=false", "-C", str(source)]
    _run([*git, "init", "-q"])
    _run([*git, "remote", "add", "origin", pins.openra_rl_repo])
    _run([*git, "fetch", "-q", "--depth=1", "origin", pins.openra_rl_commit])
    _run([*git, "checkout", "-q", "FETCH_HEAD"])
    for patch in patches:
        log.info("applying %s", patch.name)
        _run([*git, "apply", str(patch)])
    engine_dir = source / "docker" / "openra-patches"
    engine_dir.mkdir()
    for patch in engine_patches:
        shutil.copy(patch, engine_dir / patch.name)
    return source


def build_command(source: Path, tag: str, pins: Pins, patches: list[Path], platform: str) -> list[str]:
    return [
        "docker",
        "build",
        "--platform",
        platform,
        "--build-arg",
        f"OPENRA_REPO={pins.openra_repo}",
        "--build-arg",
        f"OPENRA_COMMIT={pins.openra_commit}",
        "--label",
        f"org.opencontainers.image.source={pins.openra_rl_repo}",
        "--label",
        f"org.opencontainers.image.revision={pins.openra_rl_commit}",
        "--label",
        f"openra-agent.openra-commit={pins.openra_commit}",
        "--label",
        f"openra-agent.patches-sha256={patches_hash(patches)}",
        "--tag",
        tag,
        str(source),
    ]


def build(work_dir: Path, repository: str, platform: str | None = None) -> str:
    platform = platform or default_platform()
    pins = load_pins()
    patches = patch_files()
    engine_patches = patch_files(ENGINE_PATCHES_DIR)
    tag = image_tag(repository, pins, patches + engine_patches, platform)
    source = prepare_source(work_dir, pins, patches, engine_patches)
    log.info("building %s for %s (this takes a while)", tag, platform)
    _run(build_command(source, tag, pins, patches + engine_patches, platform), quiet=False)
    return tag


def push(tag: str) -> str:
    _run(["docker", "push", tag], quiet=False)
    repository = tag.rsplit(":", 1)[0]
    digests = _run(
        ["docker", "image", "inspect", "--format", "{{range .RepoDigests}}{{println .}}{{end}}", tag]
    )
    for reference in digests.split():
        if reference.startswith(f"{repository}@sha256:"):
            return reference
    raise RuntimeError(f"no registry digest for {tag} after push: {digests!r}")


def _run(command: list[str], quiet: bool = True) -> str:
    log.debug("running %s", " ".join(command))
    result = subprocess.run(command, check=False, text=True, capture_output=quiet)
    if result.returncode != 0:
        detail = f": {result.stderr.strip()}" if quiet and result.stderr else ""
        raise RuntimeError(f"{' '.join(command[:3])} ... failed with exit code {result.returncode}{detail}")
    return result.stdout if quiet else ""


def _make_writable_and_retry(function, path, _error) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)
