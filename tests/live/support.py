"""What the live tests share. To check an image before it's pinned, set `OA_LIVE_IMAGE` to its tag and `OA_LIVE_URL` to a
server running it."""

import base64
import contextlib
import os
import struct
import subprocess
import uuid

from openra_env.client import OpenRAEnv
from openra_env.models import OpenRAAction

from openra_agent.battle.scenario import Scenario
from openra_agent.core.config import load_config
from openra_agent.core.config import server_image as configured_image
from openra_agent.core.live_client import LiveGameClient

TICKS = 10
TIMEOUT = 30.0  # for calls that may hang: a game over during reset would otherwise take about 120 s to fail


def server_url() -> str:
    return os.environ.get("OA_LIVE_URL") or load_config().get("server.url")


def server_image() -> str:
    return os.environ.get("OA_LIVE_IMAGE") or configured_image(load_config())


@contextlib.contextmanager
def play(map_data: bytes, url: str | None = None, timeout: float = TIMEOUT):
    """A `LiveGameClient` already reset to this map, with the first observation as `client.first`."""
    client = LiveGameClient(url or server_url(), TICKS, lambda _: map_data, message_timeout=timeout)
    try:
        client.first = client.reset(Scenario("check", 0, 0))
        yield client
    finally:
        client.close()


def run(client: LiveGameClient, steps: int, commands=()):
    """Step until `steps` have run or the game is over; `commands` go in the first step only."""
    observation = client.step(list(commands), TICKS)
    for _ in range(steps - 1):
        if observation.done:
            break
        observation = client.step([], TICKS)
    return observation


def spatial_at(raw, channel: int, x: int, y: int) -> float:
    """One value of `raw.spatial_map`, a float32 array of shape (height, width, channels)."""
    index = (y * raw.map_info.width + x) * raw.spatial_channels + channel
    return struct.unpack_from("<f", base64.b64decode(raw.spatial_map), index * 4)[0]


class RawGame:
    """OpenRA-RL's client without `LiveGameClient`, for what it hides: here, passing a seed to reset."""

    def __init__(self, url: str | None = None, timeout: float = TIMEOUT) -> None:
        self.env = OpenRAEnv(base_url=url or server_url(), message_timeout_s=timeout).sync()
        self.env.connect()

    def reset(self, map_data: bytes, seed: int):
        encoded = base64.b64encode(map_data).decode("ascii")
        name = f"oa_raw_{uuid.uuid4().hex[:8]}.oramap"
        return self.env.reset(map_data=encoded, map_name=name, bot_type="", seed=seed)

    def step(self):
        return self.env.step(OpenRAAction(commands=[]))

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.env.close()


def docker(*args: str, timeout: float = 60.0) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=True)
    return done.stdout.strip()
