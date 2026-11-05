"""The pool's logic, against a fake Docker: no server and no Docker needed. tests/live/test_pool_live.py runs the real thing."""

import pytest

from openra_agent.core.config import load_config, machine_architecture, server_image
from openra_agent.server.build import all_patches_hash
from openra_agent.server.pool import POOL_LABEL, Pool, PoolError, PoolSpec, Supervisor

IMAGE = "repo@sha256:abc"


class FakeDocker:
    """Containers as a dict of name -> status, with a log of what was asked."""

    def __init__(self, architecture="amd64", image_architecture="amd64", patches=None, local=True):
        self.host_architecture = architecture
        self.calls: list[tuple] = []
        self.containers: dict[str, str] = {}
        self.labels: dict[str, dict] = {}
        self.ids: dict[str, str] = {}
        self.local = local
        self.pull_fails = False
        self.copy_fails = False
        self.info = {
            "id": "sha256:local",
            "architecture": image_architecture,
            "digests": [IMAGE],
            "labels": {"openra-agent.patches-sha256": patches or all_patches_hash()},
        }

    def architecture(self):
        return self.host_architecture

    def image_info(self, image):
        return self.info if self.local else None

    def pull(self, image):
        self.calls.append(("pull", image))
        if self.pull_fails:
            raise PoolError("docker pull failed: denied")
        self.local = True

    def start(self, name, port, image, labels, env, memory=None):
        self.calls.append(("start", name, port, image, labels, env))
        self.memory = memory
        self.containers[name] = "running"
        self.labels[name] = labels
        self.ids[name] = self.info["id"]

    def remove(self, name):
        self.calls.append(("remove", name))
        self.containers.pop(name)

    def kill(self, name):
        self.containers[name] = "exited"

    def names(self, label, value):
        return [
            name
            for name, labels in self.labels.items()
            if labels.get(label) == value and name in self.containers
        ]

    def status(self, name):
        return self.containers.get(name, "missing")

    def image_of(self, name):
        return self.ids[name]

    def logs(self, name, lines=20):
        return "fake logs"

    def state(self, name):
        return f"{self.status(name)} OOMKilled=false exit=0"

    def copy_out(self, name, path, destination):
        if self.copy_fails:
            raise PoolError("no such file")
        destination.write_text(f"{name}:{path}", encoding="utf-8")

    def shell(self, name, command):
        return "0"


def make_pool(docker=None, probe=lambda url, timeout: None, containers=2, sessions=4):
    spec = PoolSpec("test", IMAGE, containers, sessions, 8100, 10, start_timeout=1)
    return Pool(spec, probe, docker or FakeDocker(), http_ok=lambda url: True)


def test_start_runs_each_container_on_its_own_port_with_a_spare_session_slot():
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    starts = [call for call in docker.calls if call[0] == "start"]
    assert [call[1:4] for call in starts] == [
        ("openra-pool-test-1", 8100, IMAGE),
        ("openra-pool-test-2", 8101, IMAGE),
    ]
    assert starts[0][4] == {POOL_LABEL: "test"}
    assert starts[0][5] == {"TICKS_PER_STEP": "10", "RECORD_REPLAYS": "false", "MAX_CONCURRENT_GAMES": "5"}
    assert pool.describe()["image"] == IMAGE and pool.describe()["image_id"] == "sha256:local"


def test_start_refuses_a_pool_that_already_has_containers():
    docker = FakeDocker()
    make_pool(docker).start()
    with pytest.raises(PoolError, match="already has containers"):
        make_pool(docker).start()


def test_a_server_that_cannot_play_fails_the_start_and_leaves_nothing_running():
    docker = FakeDocker()
    with pytest.raises(PoolError, match="can't play"):
        make_pool(docker, probe=lambda url, timeout: "CAPACITY_REACHED").start()
    assert docker.containers == {}


def test_a_container_that_never_serves_fails_the_start():
    docker = FakeDocker()
    pool = Pool(
        PoolSpec("test", IMAGE, 1, 1, 8100, 10, start_timeout=0),
        lambda u, t: None,
        docker,
        http_ok=lambda u: False,
    )
    with pytest.raises(PoolError, match="wasn't serving"):
        pool.start()
    assert docker.containers == {}


def test_an_image_for_another_architecture_is_refused():
    with pytest.raises(PoolError, match="emulation"):
        make_pool(FakeDocker(architecture="arm64", image_architecture="amd64")).start()


def test_an_image_from_other_patches_is_refused():
    with pytest.raises(PoolError, match="built from patches"):
        make_pool(FakeDocker(patches="something else")).start()


def test_a_digest_the_local_image_does_not_have_is_refused():
    docker = FakeDocker()
    docker.info["digests"] = ["repo@sha256:other"]
    with pytest.raises(PoolError, match="digests"):
        make_pool(docker).start()


def test_a_tag_needs_no_digest_so_an_image_can_be_tried_before_it_is_pinned():
    docker = FakeDocker()
    docker.info["digests"] = []
    pool = Pool(
        PoolSpec("test", "repo:tag", 1, 1, 8100, 10, start_timeout=1),
        lambda u, t: None,
        docker,
        http_ok=lambda u: True,
    )
    pool.start()
    assert pool.check()[0].ok


def test_a_missing_image_is_pulled_and_a_failed_pull_mentions_the_login():
    docker = FakeDocker(local=False)
    make_pool(docker).start()
    assert ("pull", IMAGE) in docker.calls
    denied = FakeDocker(local=False)
    denied.pull_fails = True
    with pytest.raises(PoolError, match="docker login ghcr.io"):
        make_pool(denied).start()


def test_stop_removes_only_this_pools_containers():
    docker = FakeDocker()
    docker.containers["openra-rl-1"] = "running"
    docker.labels["openra-rl-1"] = {}
    docker.containers["openra-pool-other-1"] = "running"
    docker.labels["openra-pool-other-1"] = {POOL_LABEL: "other"}
    pool = make_pool(docker)
    pool.start()
    assert sorted(pool.stop()) == ["openra-pool-test-1", "openra-pool-test-2"]
    assert sorted(docker.containers) == ["openra-pool-other-1", "openra-rl-1"]


def test_stop_cleans_up_exited_containers_too():
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.kill("openra-pool-test-1")
    pool.stop()
    assert docker.containers == {}


def test_replace_removes_the_container_and_starts_a_new_one_on_the_same_port():
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.calls.clear()
    pool.replace(1)
    assert [call[:2] for call in docker.calls] == [
        ("remove", "openra-pool-test-2"),
        ("start", "openra-pool-test-2"),
    ]
    assert docker.calls[1][2] == 8101


def test_check_judges_by_the_reset_not_by_the_container_status():
    docker = FakeDocker()
    answers = {"http://127.0.0.1:8100": None, "http://127.0.0.1:8101": "engine out of memory"}
    calls = [0]

    def probe(url, timeout):
        calls[0] += 1
        return None if calls[0] <= 2 else answers[url]  # the two checks made by start pass

    pool = make_pool(docker, probe=probe)
    pool.start()
    first, second = pool.check()
    assert first.ok and first.container == "running"
    assert not second.ok and second.container == "running" and second.problem == "engine out of memory"


def test_check_reports_dead_and_missing_containers_without_probing():
    docker = FakeDocker()
    probed = []
    pool = make_pool(docker, probe=lambda url, timeout: probed.append(url))
    pool.start()
    probed.clear()
    docker.kill("openra-pool-test-1")
    docker.remove("openra-pool-test-2")
    states = pool.check()
    assert [state.container for state in states] == ["exited", "missing"]
    assert not any(state.ok for state in states) and probed == []


def test_check_notices_a_container_from_another_image():
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.ids["openra-pool-test-1"] = "sha256:other"
    first, second = pool.check()
    assert "runs image sha256:other" in first.problem and second.ok


def test_assign_gives_one_session_per_worker_spread_over_the_containers():
    pool = make_pool(containers=2, sessions=2)
    assigned = pool.assign(4)
    assert [item.server for item in assigned] == [0, 1, 0, 1]
    assert [item.worker for item in assigned] == [0, 1, 2, 3]
    assert assigned[1].url == "http://127.0.0.1:8101"
    with pytest.raises(PoolError, match="don't fit"):
        pool.assign(5)
    with pytest.raises(PoolError, match="don't fit"):
        pool.assign(0)


def test_a_pool_needs_at_least_one_of_each():
    with pytest.raises(PoolError, match="at least"):
        PoolSpec("test", IMAGE, 0, 1, 8100, 10)


def test_supervisor_replaces_a_dead_server_once_however_many_workers_report_it():
    docker = FakeDocker()
    now = [100.0]
    pool = make_pool(docker)
    pool.start()
    supervisor = Supervisor(pool, clock=lambda: now[0])
    docker.kill("openra-pool-test-1")
    docker.calls.clear()
    assert supervisor.report(0, failed_at=99.0) is True
    now[0] = 101.0
    assert supervisor.report(0, failed_at=99.5) is False  # happened before the replacement finished
    assert [call[0] for call in docker.calls].count("start") == 1
    assert supervisor.replacements == {0: 1}


def test_supervisor_leaves_a_server_that_passes_its_check():
    # A session can be lost to the idle reaper or a crashed game, with nothing wrong with the server.
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.calls.clear()
    supervisor = Supervisor(pool)
    assert supervisor.report(1, failed_at=supervisor.clock()) is False
    assert docker.calls == [] and not supervisor.replacements


def test_supervisor_replaces_a_running_server_that_fails_its_check():
    docker = FakeDocker()
    healthy = [True]
    pool = make_pool(docker, probe=lambda url, timeout: None if healthy[0] else "reset failed")
    pool.start()
    healthy[0] = False
    supervisor = Supervisor(pool)
    original = pool._wait_until_playing
    pool._wait_until_playing = lambda server: None  # the new container is fine
    assert supervisor.report(0, failed_at=supervisor.clock()) is True
    pool._wait_until_playing = original


def test_a_replaced_servers_logs_are_kept_since_removing_it_deletes_them(tmp_path):
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.kill("openra-pool-test-1")
    supervisor = Supervisor(pool, log_dir=tmp_path)
    assert supervisor.report(0, failed_at=supervisor.clock()) is True
    saved = tmp_path / "replaced-1"
    assert "exited" in (saved / "openra-pool-test-1.docker.log").read_text(encoding="utf-8")
    assert "rl-bridge.log" in (saved / "openra-pool-test-1.rl-bridge.log").read_text(encoding="utf-8")


def test_failing_to_save_logs_never_gets_in_the_way(tmp_path):
    docker = FakeDocker()
    pool = make_pool(docker)
    pool.start()
    docker.copy_fails = True
    pool.save_logs(0, tmp_path)  # no exception
    assert (tmp_path / "openra-pool-test-1.docker.log").exists()


def test_a_memory_limit_reaches_the_container():
    docker = FakeDocker()
    spec = PoolSpec("test", IMAGE, 1, 1, 8100, 10, start_timeout=1, memory="2g")
    Pool(spec, lambda u, t: None, docker, http_ok=lambda u: True).start()
    assert docker.memory == "2g"


def test_supervisor_gives_up_on_a_server_that_keeps_dying():
    docker = FakeDocker()
    now = [0.0]
    pool = make_pool(docker, containers=1)
    pool.start()
    supervisor = Supervisor(pool, clock=lambda: now[0])
    with pytest.raises(PoolError, match="gave up"):
        for attempt in range(10):
            docker.kill("openra-pool-test-1")
            now[0] = float(attempt)
            supervisor.report(0, failed_at=now[0])


def test_spec_from_config_uses_this_architectures_pin_and_the_machines_size():
    config = load_config(
        overrides=[
            "server.image=null",
            "server.images.amd64=amd-image",
            "server.images.arm64=arm-image",
            "server.pool.containers=3",
            "server.pool.sessions=5",
        ]
    )
    assert server_image(config, "amd64") == "amd-image"
    assert server_image(config, "arm64") == "arm-image"
    spec = PoolSpec.from_config(config, name="mine", base_port=9000)
    assert spec.image == server_image(config, machine_architecture())
    assert (spec.name, spec.containers, spec.sessions, spec.base_port) == ("mine", 3, 5, 9000)


def test_server_image_override_wins_over_the_pins():
    config = load_config(overrides=["server.image=tried-tag", "server.images.amd64=amd-image"])
    assert server_image(config, "amd64") == "tried-tag"


def test_no_pin_for_this_architecture_explains_what_to_do():
    config = load_config(
        overrides=["server.image=null", "server.images.amd64=null", "server.images.arm64=null"]
    )
    with pytest.raises(PoolError, match="no server image is pinned"):
        PoolSpec.from_config(config)
