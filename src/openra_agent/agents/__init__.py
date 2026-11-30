from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.agents.random import RandomAgent
from openra_agent.agents.teacher import LabelPlayer, Teacher
from openra_agent.core.interfaces import Agent
from openra_agent.squads.manager import SquadManager

AGENT_NAMES = ("attack-nearest", "random", "teacher", "teacher-labels")
NOISY_AGENTS = ("teacher",)  # agents that take a noise share
VLA_PREFIX = "vla:"  # vla:<checkpoint> plays a trained SmolVLA checkpoint


def make_agent(name: str, seed: int = 0, noise: float = 0.0) -> Agent:
    if noise and name not in NOISY_AGENTS:
        raise ValueError(f"only {', '.join(NOISY_AGENTS)} can play with noise, not {name}")
    if name == "attack-nearest":
        return AttackNearest()
    if name == "random":
        return RandomAgent(seed)
    if name == "teacher":
        return SquadManager(Teacher(noise=noise, seed=seed))
    if name == "teacher-labels":
        return SquadManager(LabelPlayer(Teacher(seed=seed)), skip_repeats=True)
    if name.startswith(VLA_PREFIX):
        from openra_agent.policies.agent import VLAAgent, VLAPolicy, checkpoint_path, vla_settings

        device, precision = vla_settings()
        return SquadManager(VLAAgent(VLAPolicy(checkpoint_path(name), device, precision)), skip_repeats=True)
    raise ValueError(
        f"no agent called {name!r}: choose from {', '.join(AGENT_NAMES)}, or {VLA_PREFIX}<checkpoint>"
    )


def agent_name(name: str) -> str:
    import argparse

    if name in AGENT_NAMES:
        return name
    if name.startswith(VLA_PREFIX):
        from openra_agent.policies.agent import checkpoint_path

        try:
            return VLA_PREFIX + str(checkpoint_path(name))
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    raise argparse.ArgumentTypeError(
        f"no agent called {name!r}: choose from {', '.join(AGENT_NAMES)}, or {VLA_PREFIX}<checkpoint>"
    )


__all__ = [
    "AGENT_NAMES",
    "NOISY_AGENTS",
    "VLA_PREFIX",
    "AttackNearest",
    "LabelPlayer",
    "RandomAgent",
    "Teacher",
    "agent_name",
    "make_agent",
]
