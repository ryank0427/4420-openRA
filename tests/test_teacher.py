from openra_agent.agents.teacher import Teacher
from openra_agent.core.interfaces import CommandsAction
from openra_agent.core.types import Observation, Unit, Verb

teacher = Teacher()
memory = teacher.make_memory()

own_unit = Unit(1, "tank", 5, 5, 1.0, 5.0, True)
enemy_unit = Unit(2, "tank", 10, 10, 1.0, 5.0, True)

# Test 1: Visible enemy
observation = Observation(
    tick=1,
    map_width=20,
    map_height=20,
    own_units=(own_unit,),
    enemy_units=(enemy_unit,),
)

memory.update(observation)
action = teacher.act(observation, memory)

assert isinstance(action, CommandsAction)
assert len(action.commands) == 1
assert action.commands[0].verb == Verb.ATTACK_MOVE
assert action.commands[0].target_x == observation.enemy_units[0].cell_x
assert action.commands[0].target_y == observation.enemy_units[0].cell_y

# Test 2: Enemy no longer visible
observation = Observation(
    tick=2,
    map_width=20,
    map_height=20,
    own_units=(own_unit,),
    enemy_units=(),
)

memory.update(observation)
action = teacher.act(observation, memory)

assert action.commands[0].verb == Verb.ATTACK_MOVE
assert action.commands[0].target_x == 10
assert action.commands[0].target_y == 10

# Test 3: No enemy history
new_memory = teacher.make_memory()
action = teacher.act(observation, new_memory)

assert action.commands[0].verb == Verb.ATTACK_MOVE
assert action.commands[0].target_x == 10
assert action.commands[0].target_y == 10

# Test 4: No friendly units
empty_observation = Observation(
    tick=3,
    map_width=20,
    map_height=20,
    own_units=(),
    enemy_units=(),
)

action = teacher.act(empty_observation, new_memory)
assert len(action.commands) == 0

print("Teacher heuristic tests passed!")