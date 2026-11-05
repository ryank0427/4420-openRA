"""
pools of sessions run in parallel on adjacent ports
"""

import json
import logging
import subprocess
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.config import Config, server_image
from openra_agent.core.live_client import LiveGameClient
from openra_agent.server.build import all_patches_hash

log = logging.getLogger(__name__)

POOL_LABEL = "openra-agent.pool"
PATCHES_LABEL = "openra-agent.patches-sha256"
CONTAINER_PORT = 8000  # lowest port running session, additional sessions run on port n + 1
SPARE_SLOTS = 1  # number of sessions above the cap allowed to be running at once
ENGINE_LOG = "/root/.config/openra/Logs/rl-bridge.log"
ENGINE_ERROR = "FastAdvance error"
CHECK_TIMEOUT = 60.0  # seconds after reset before session times out
PULL_TIMEOUT = 1800.0  # single session max memory usage
SAVED_LOG_LINES = 5000

CHECK_SCENARIO = Scenario("check", 16, 12, [UnitSpec("e1", 3, 3)], [UnitSpec("e1", 12, 8)], EnemyControl.HOLD)

Probe = Callable[[str, float], str | None]  # (url, timeout) -> error message, or None


class PoolError(RuntimeError):
    """a pool that can not start"""


@dataclass(frozen=True)
class PoolSpec:
    name: str
    image: str
    containers: int
    sessions: int  # per container
    base_port: int
    ticks_per_step: int
    start_timeout: float = 180.0
    memory: str | None = None  # Docker's --memory, e.g. 2g; none by default

    def __post_init__(self) -> None:
        if self.containers < 1 or self.sessions < 1:
            raise PoolError(f"a pool needs at least 1x1, not {self.containers}x{self.sessions}")

    @classmethod
    def from_config(cls, config: Config, name: str = "main", **changes: Any) -> "PoolSpec":
        image = server_image(config)
        if not image:
            raise PoolError(
                "no server image is pinned for this machine's architecture. Build one with `uv run oa server build`, "
                "then try it with --set server.image=<tag>, or pin it in server.images"
            )
        values = {
            "name": name,
            "image": image,
            "containers": config.get("server.pool.containers"),
            "sessions": config.get("server.pool.sessions"),
            "base_port": config.get("server.pool.base_port"),
            "ticks_per_step": config.get("runner.ticks_per_step"),
            "start_timeout": config.get("server.pool.start_timeout"),
            "memory": config.get("server.pool.memory"),
        }
        return cls(**(values | changes))


@dataclass(frozen=True)
class Server:
    index: int
    name: str
    port: int

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@dataclass(frozen=True)
class Assignment:
    """
    one worker's session
    """

    worker: int
    server: int
    url: str


@dataclass(frozen=True)
class ServerState:
    server: Server
    container: str  # status from docker, or "missing"
    problem: str | None

    @property
    def ok(self) -> bool:
        return self.problem is None


class Docker:

    def __init__(self, timeout: float = 120.0) -> None:
        self.timeout = timeout

    def _run(self, *args: str, timeout: float | None = None) -> str:
        try:
            done = subprocess.run(
                ["docker", *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise PoolError(f"docker {args[0]} failed: {error}. Is Docker running?") from error
        if done.returncode != 0:
            raise PoolError(f"docker {' '.join(args[:2])} failed: {done.stderr.strip()}")
        return done.stdout.strip()

    def architecture(self) -> str:
        return self._run("version", "--format", "{{.Server.Arch}}")

    def image_info(self, image: str) -> dict[str, Any] | None:
        try:
            found = self._run("image", "inspect", "--format", "{{json .}}", image)
        except PoolError as error:
            if "no such" in str(error).lower():
                return None
            raise
        details = json.loads(found)
        return {
            "id": details["Id"],
            "architecture": details["Architecture"],
            "digests": details.get("RepoDigests") or [],
            "labels": (details.get("Config") or {}).get("Labels") or {},
        }

    def pull(self, image: str) -> None:
        self._run("pull", image, timeout=PULL_TIMEOUT)

    def start(
        self,
        name: str,
        port: int,
        image: str,
        labels: dict[str, str],
        env: dict[str, str],
        memory: str | None = None,
    ) -> None:
        settings = [item for key, value in env.items() for item in ("-e", f"{key}={value}")]
        tags = [item for key, value in labels.items() for item in ("--label", f"{key}={value}")]
        limit = ["--memory", memory] if memory else []
        ports = f"127.0.0.1:{port}:{CONTAINER_PORT}"
        self._run("run", "-d", "--name", name, "-p", ports, *limit, *tags, *settings, image)

    def remove(self, name: str) -> None:
        self._run("rm", "-f", name)

    def kill(self, name: str) -> None:
        self._run("kill", name)

    def names(self, label: str, value: str) -> list[str]:
        found = self._run("ps", "-a", "--filter", f"label={label}={value}", "--format", "{{.Names}}")
        return found.split()

    def status(self, name: str) -> str:
        try:
            return self._run("inspect", "--format", "{{.State.Status}}", name)
        except PoolError:
            return "missing"

    def image_of(self, name: str) -> str:
        return self._run("inspect", "--format", "{{.Image}}", name)

    def state(self, name: str) -> str:
        return self._run(
            "inspect",
            "--format",
            "{{.State.Status}} OOMKilled={{.State.OOMKilled}} exit={{.State.ExitCode}}",
            name,
        )

    def copy_out(self, name: str, path: str, destination: Path) -> None:
        self._run("cp", f"{name}:{path}", str(destination))

    def shell(self, name: str, command: str) -> str:
        return self._run("exec", name, "sh", "-c", command)

    def logs(self, name: str, lines: int = 20) -> str:
        done = subprocess.run(
            ["docker", "logs", "--tail", str(lines), name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            check=False,
        )
        return (done.stdout + done.stderr).strip()


def reset_probe(map_writer: Callable[[Scenario], bytes], ticks_per_step: int) -> Probe:
    """resets a server and runs a single step to test if it is working."""

    def probe(url: str, timeout: float) -> str | None:
        client = LiveGameClient(url, ticks_per_step, map_writer, message_timeout=timeout)
        try:
            client.reset(CHECK_SCENARIO)
            client.step([], ticks_per_step)
            return None
        except Exception as error:
            return repr(error)
        finally:
            client.close()

    return probe


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


class Pool:
    def __init__(
        self,
        spec: PoolSpec,
        probe: Probe,
        docker: Docker | None = None,
        http_ok: Callable[[str], bool] = _http_ok,
    ) -> None:
        self.spec = spec
        self.probe = probe
        self.docker = docker or Docker()
        self.http_ok = http_ok
        self.servers = [
            Server(index, f"openra-pool-{spec.name}-{index + 1}", spec.base_port + index)
            for index in range(spec.containers)
        ]
        self.image: dict[str, Any] | None = None

    def start(self) -> None:
        existing = self.docker.names(POOL_LABEL, self.spec.name)
        if existing:
            raise PoolError(
                f"pool {self.spec.name} already has containers ({', '.join(existing)}): "
                f"remove them with `uv run oa server down --name {self.spec.name}`"
            )
        self.image = self._checked_image()
        try:
            for server in self.servers:
                self._start_container(server)
            for server in self.servers:
                self._wait_until_playing(server)
        except BaseException:
            self.stop()
            raise
        log.info(
            "pool %s: %d x %d running, %s",
            self.spec.name,
            self.spec.containers,
            self.spec.sessions,
            self.spec.image,
        )

    def stop(self) -> list[str]:
        names = self.docker.names(POOL_LABEL, self.spec.name)
        for name in names:
            self.docker.remove(name)
        return names

    def replace(self, index: int) -> None:
        server = self.servers[index]
        if self.docker.status(server.name) != "missing":
            self.docker.remove(server.name)
        self._start_container(server)
        self._wait_until_playing(server)

    def check_server(self, index: int) -> ServerState:
        server = self.servers[index]
        status = self.docker.status(server.name)
        if status != "running":
            return ServerState(server, status, f"the container is {status}")
        image = self.image or self._checked_image()
        self.image = image
        running = self.docker.image_of(server.name)
        if running != image["id"]:
            return ServerState(server, status, f"it runs image {running}, not {self.spec.image}")
        return ServerState(server, status, self.probe(server.url, CHECK_TIMEOUT))

    def check(self) -> list[ServerState]:
        return [self.check_server(server.index) for server in self.servers]

    def assign(self, workers: int) -> list[Assignment]:
        capacity = self.spec.containers * self.spec.sessions
        if not 1 <= workers <= capacity:
            raise PoolError(
                f"{workers} workers don't fit a pool of {self.spec.containers}x{self.spec.sessions}"
            )
        return [
            Assignment(worker, worker % self.spec.containers, self.servers[worker % self.spec.containers].url)
            for worker in range(workers)
        ]

    def describe(self) -> dict[str, Any]:
        image = self.image or self._checked_image()
        return {
            "name": self.spec.name,
            "containers": self.spec.containers,
            "sessions": self.spec.sessions,
            "image": self.spec.image,
            "image_id": image["id"],
            "architecture": image["architecture"],
            "patches_sha256": image["labels"].get(PATCHES_LABEL),
            "ticks_per_step": self.spec.ticks_per_step,
        }

    def engine_memory_mb(self, index: int) -> float:
        found = self.docker.shell(self.servers[index].name, "ps -C dotnet -o rss= | head -1")
        return int(found or 0) / 1024

    def engine_errors(self, index: int) -> int:
        """Games that have crashed inside this container"""
        found = self.docker.shell(
            self.servers[index].name, f"grep -c '{ENGINE_ERROR}' {ENGINE_LOG} 2>/dev/null || true"
        )
        return int(found or 0)

    def save_logs(self, index: int, directory: Path) -> None:
        """logs container failure info before it terminates"""
        name = self.servers[index].name
        try:
            directory.mkdir(parents=True, exist_ok=True)
            output = f"{self.docker.state(name)}\n{self.docker.logs(name, SAVED_LOG_LINES)}\n"
            (directory / f"{name}.docker.log").write_text(output, encoding="utf-8")
            self.docker.copy_out(name, ENGINE_LOG, directory / f"{name}.rl-bridge.log")
        except (PoolError, OSError, subprocess.SubprocessError) as error:
            log.warning("couldn't save all the logs of %s: %s", name, error)

    def _checked_image(self) -> dict[str, Any]:
        image = self.spec.image
        info = self.docker.image_info(image)
        if info is None:
            log.info("pulling %s (about 1.8 GB)", image)
            try:
                self.docker.pull(image)
            except PoolError as error:
                raise PoolError(
                    f"{error}. The image is private: has this machine run `docker login ghcr.io`?"
                ) from error
            info = self.docker.image_info(image)
            if info is None:
                raise PoolError(f"{image} isn't here even after pulling it")
        architecture = self.docker.architecture()
        if info["architecture"] != architecture:
            raise PoolError(
                f"{image} is {info['architecture']} and Docker here is {architecture}: it would run under emulation, "
                "so nothing measured on it would hold. Pin this architecture's own image in server.images"
            )
        if "@sha256:" in image and image not in info["digests"]:
            raise PoolError(f"the local image found for {image} has digests {info['digests']}, not that one")
        patches = info["labels"].get(PATCHES_LABEL)
        expected = all_patches_hash()
        if patches != expected:
            raise PoolError(
                f"{image} was built from patches {patches}, and this checkout's are {expected}. Build it with "
                "`uv run oa server build` and pin the result"
            )
        return info

    def _start_container(self, server: Server) -> None:
        self.docker.start(
            server.name,
            server.port,
            self.spec.image,
            labels={POOL_LABEL: self.spec.name},
            env={
                "TICKS_PER_STEP": str(self.spec.ticks_per_step),
                "RECORD_REPLAYS": "false",
                "MAX_CONCURRENT_GAMES": str(self.spec.sessions + SPARE_SLOTS),
            },
            memory=self.spec.memory,
        )

    def _wait_until_playing(self, server: Server) -> None:
        deadline = time.monotonic() + self.spec.start_timeout
        while not self.http_ok(server.url):
            status = self.docker.status(server.name)
            if status != "running":
                raise PoolError(f"{server.name} is {status} before serving: {self.docker.logs(server.name)}")
            if time.monotonic() > deadline:
                raise PoolError(f"{server.name} wasn't serving after {self.spec.start_timeout} s")
            time.sleep(0.5)
        problem = self.probe(server.url, self.spec.start_timeout)
        if problem:
            raise PoolError(f"{server.name} is up but can't play: {problem}")


class Supervisor:
    """
    assigns workers to servers and decides when servers should be replaced
    """

    def __init__(
        self, pool: Pool, clock: Callable[[], float] = time.time, log_dir: Path | None = None
    ) -> None:
        self.pool = pool
        self.clock = clock
        self.log_dir = log_dir
        self.max_replacements = 3 * pool.spec.containers
        self.replacements: Counter[int] = Counter()
        self._settled: dict[int, float] = {}

    def report(self, index: int, failed_at: float) -> bool:
        if failed_at < self._settled.get(index, 0.0):
            return False
        state = self.pool.check_server(index)
        if state.ok:
            log.warning("%s passed its check after a worker failed there", state.server.name)
            self._settled[index] = self.clock()
            return False
        if sum(self.replacements.values()) >= self.max_replacements:
            raise PoolError(f"gave up after {self.max_replacements} replacements: {state.problem}")
        log.warning(
            "replacing %s, which failed its check: %s. Its last output:\n%s",
            state.server.name,
            state.problem,
            self.pool.docker.logs(state.server.name),
        )
        if self.log_dir is not None:
            self.pool.save_logs(index, self.log_dir / f"replaced-{sum(self.replacements.values()) + 1}")
        self.pool.replace(index)
        self.replacements[index] += 1
        self._settled[index] = self.clock()
        return True
