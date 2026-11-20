from openra_agent.battle.scenario import Scenario, UnitSpec
from openra_agent.core.interfaces import Agent, CommandsAction, Memory
from openra_agent.core.types import Command, Observation, Unit, Verb
from openra_agent.squads.manager import SquadManager

class FakeAgent(Agent):
    pass

class RecordingMemory(Memory):
    def __init__(self):
        self.observations = []

    def update(self, observation: Observation) -> None:
        self.observations.append(observation)

class MemoryAgent(Agent):
    def make_memory(self) -> Memory:
        return RecordingMemory()

def test_start_battle_creates_one_agent_per_squad():
    # Tests that each squad gets its own agent
    scenario = Scenario(
        name="two_squads",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("e1", 3, 2, squad=0),
            UnitSpec("1tnk", 10, 2, squad=1),
        ),
    )

    manager = SquadManager(FakeAgent)
    manager.start_battle(scenario)

    assert list(manager.squad_agents.keys()) == [0, 1]
    assert len(manager.squad_agents) == 2
    assert manager.squad_agents[0] is not manager.squad_agents[1]

def test_make_memory_creates_memory_for_each_squad():
    # Tests that each squad gets its own memory
    scenario = Scenario(
        name="two_squads",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("1tnk", 10, 2, squad=1)
        ),
    )

    manager = SquadManager(FakeAgent)
    manager.start_battle(scenario)
    memory = manager.make_memory()

    assert list(memory.squad_memories.keys()) == [0, 1]
    assert memory.squad_memories[0] is not memory.squad_memories[1]

# Test squad observations only contain units for that squad
def test_squad_observation_only_contains_units_for_that_squad():
    scenario = Scenario(
        name="two_squads",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("1tnk", 10, 2, squad=1),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(201, "1tnk", 10, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    manager = SquadManager(FakeAgent)
    manager.start_battle(scenario)
    memory = manager.make_memory()

    memory.update(state)

    squad_0_state = manager._squad_observation(
        state,
        memory.tracker,
        0,
    )

    squad_1_state = manager._squad_observation(
        state,
        memory.tracker,
        1,
    )

    assert [unit.actor_id for unit in squad_0_state.own_units] == [101]
    assert [unit.actor_id for unit in squad_1_state.own_units] == [201]

# Tests that commands from multiple squads are combined into one action
def test_act_combines_commands_from_each_squad():
    scenario = Scenario(
        name="two_squads",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("1tnk", 10, 2, squad=1),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(201, "1tnk", 10, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    class CommandAgent(Agent):
        def act(self, state: Observation, memory):
            unit = state.own_units[0]
            return CommandsAction(
                (Command(Verb.STOP, actor_id=unit.actor_id),)
            )
        
    manager = SquadManager(CommandAgent)
    manager.start_battle(scenario)
    memory = manager.make_memory()
    memory.update(state)

    action = manager.act(state, memory)

    assert isinstance(action, CommandsAction)
    assert [command.actor_id for command in action.commands] == [101, 201]

def test_each_squad_memory_receives_its_own_units():
    scenario = Scenario(
        name="two_squads",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("1tnk", 10, 2, squad=1),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(201, "1tnk", 10, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    manager = SquadManager(MemoryAgent)
    manager.start_battle(scenario)
    memory = manager.make_memory()

    memory.update(state)

    squad_0_state = memory.squad_memories[0].observations[0]
    squad_1_state = memory.squad_memories[1].observations[0]

    assert [unit.actor_id for unit in squad_0_state.own_units] == [101]
    assert [unit.actor_id for unit in squad_1_state.own_units] == [201]