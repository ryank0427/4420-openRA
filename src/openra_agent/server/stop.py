"""
use `uv run oa stop` to terminate all processes originating from this project
includes those running in parallel and other terminal windows
finishes logging before terminating
"""

import contextlib
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

import psutil

PROJECT_NAME = 'name = "openra-agent"'
PROCESS_NAMES = ("python", "oa", "pytest")
EDITOR_TOOLS = ("lsp", "language", "debugpy", "ruff", "mypy")
IMAGE_LABEL = (
    "openra-agent.patches-sha256"
)
POOL_LABEL = "openra-agent.pool"
WAIT_SECONDS = 5.0
PASSES = 3

RunDocker = Callable[..., str]


def in_project(folder: str | None, cache: dict[Path, bool] | None = None) -> bool:
    if not folder:
        return False
    cache = {} if cache is None else cache
    start = Path(folder)
    if start not in cache:
        cache[start] = False
        for directory in (start, *start.parents):
            with contextlib.suppress(OSError):
                text = (directory / "pyproject.toml").read_text(encoding="utf-8")
                cache[start] = PROJECT_NAME in text
                break
    return cache[start]


def has_our_name(name: str | None) -> bool:
    return bool(name) and Path(name.lower()).stem.partition(".")[0].rstrip("0123456789") in PROCESS_NAMES


def is_editor_tool(command: Iterable[str]) -> bool:
    text = " ".join(command).lower()
    return any(tool in text for tool in EDITOR_TOOLS)


def find_processes() -> list[psutil.Process]:
    me = psutil.Process()
    keep = {me.pid, *(parent.pid for parent in me.parents())}
    cache: dict[Path, bool] = {}
    found: dict[int, psutil.Process] = {}
    for process in psutil.process_iter(
        ["name"]
    ):
        if process.pid in keep or not has_our_name(process.info["name"]):
            continue
        with contextlib.suppress(psutil.Error):
            if not is_editor_tool(process.cmdline()) and in_project(process.cwd(), cache):
                found[process.pid] = process
                found |= {child.pid: child for child in process.children(recursive=True)}
    return [process for pid, process in found.items() if pid not in keep]


def terminate(processes: list[psutil.Process]) -> list[psutil.Process]:
    for process in processes:
        with contextlib.suppress(psutil.Error):
            process.terminate()
    _, alive = psutil.wait_procs(processes, timeout=WAIT_SECONDS)
    for process in alive:
        with contextlib.suppress(psutil.Error):
            process.kill()
    return psutil.wait_procs(alive, timeout=WAIT_SECONDS)[1]


def describe(process: psutil.Process) -> str:
    try:
        return f"{process.pid} {' '.join(process.cmdline())[:100]}"
    except psutil.Error:
        return f"{process.pid} (already gone)"


def run_docker(*args: str) -> str:
    done = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=True,
    )
    return done.stdout.strip()


def find_containers(docker: RunDocker = run_docker) -> list[str]:
    names: set[str] = set()
    for label in (IMAGE_LABEL, POOL_LABEL):
        names |= set(docker("ps", "-a", "--filter", f"label={label}", "--format", "{{.Names}}").split())
    return sorted(names)


def stop(dry_run: bool = False, docker: RunDocker = run_docker) -> int:
    problem = False

    processes = find_processes()
    print(f"{len(processes)} processes" + (" would be stopped" if dry_run else ""))
    for process in processes:
        print(f"  {describe(process)}")
    if not dry_run:
        for _ in range(PASSES):
            if not processes:
                break
            survivors = terminate(processes)
            if survivors:
                problem = True
                print(f"  could not stop: {', '.join(describe(process) for process in survivors)}")
            processes = [
                process for process in find_processes() if process.pid not in {s.pid for s in survivors}
            ]

    try:
        containers = find_containers(docker)
        print(f"{len(containers)} containers" + (" would be removed" if dry_run else ""))
        for name in containers:
            print(f"  {name}")
            if not dry_run:
                docker("rm", "-f", name)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as error:
        problem = True
        print(f"could not check containers, so some may still be running: {error}. Is Docker running?")
    return 1 if problem else 0
