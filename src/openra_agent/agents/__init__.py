from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.agents.random import RandomAgent
from openra_agent.agents.teacher import Teacher
from openra_agent.core.interfaces import Agent
from openra_agent.squads.manager import SquadManager

AGENT_NAMES = ("attack-nearest", "random", "teacher")


def make_agent(name: str, seed: int = 0) -> Agent:
    if name == "attack-nearest":
        return AttackNearest()
    if name == "random":
        return RandomAgent(seed)
    if name == "teacher":
        return SquadManager(Teacher(seed=seed))
    raise ValueError(f"no agent called {name!r}: choose from {', '.join(AGENT_NAMES)}")


__all__ = ["AGENT_NAMES", "AttackNearest", "RandomAgent", "Teacher", "make_agent"]
