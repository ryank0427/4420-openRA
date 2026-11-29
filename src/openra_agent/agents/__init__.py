from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.agents.random import RandomAgent
from openra_agent.agents.teacher import LabelPlayer, Teacher
from openra_agent.core.interfaces import Agent
from openra_agent.squads.manager import SquadManager

AGENT_NAMES = ("attack-nearest", "random", "teacher", "teacher-labels")
NOISY_AGENTS = ("teacher",)  # agents that take a noise share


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
    raise ValueError(f"no agent called {name!r}: choose from {', '.join(AGENT_NAMES)}")


__all__ = [
    "AGENT_NAMES",
    "NOISY_AGENTS",
    "AttackNearest",
    "LabelPlayer",
    "RandomAgent",
    "Teacher",
    "make_agent",
]
