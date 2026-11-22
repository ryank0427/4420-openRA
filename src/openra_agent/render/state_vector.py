"""
converts most relevant state information into a vector
"""

from openra_agent.core.types import Observation

STATE_SIZE = 32  # random initial value, adjust according to openVLA specs


def state_vector(state: Observation) -> list[float]:
    raise NotImplementedError("Not built yet")
