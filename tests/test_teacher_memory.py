from openra_agent.agents.teacher import TeacherMemory
from openra_agent.core.types import Observation, Unit

memory = TeacherMemory()

enemy = Unit(
    actor_id=42,
    type="tank",
    cell_x=10,
    cell_y=15,
    hp=1.0,
    attack_range=5.0,
    is_idle=False,
)

# Enemy is visible at tick 10
obs1 = Observation(
    tick=10,
    map_width=64,
    map_height=64,
    own_units=(),
    enemy_units=(enemy,),
)

memory.update(obs1)

assert memory.last_seen_enemies[42] == enemy
assert memory.last_seen_ticks[42] == 10

# Enemy disappears at tick 11
obs2 = Observation(
    tick = 11,
    map_width=64,
    map_height=64,
    own_units=(),
    enemy_units=(),
)

memory.update(obs2)

assert memory.last_seen_enemies[42] == enemy
assert memory.last_seen_ticks[42] == 10

# Enemy appears again at a new position
moved_enemy = Unit(
    actor_id=42,
    type="tank",
    cell_x=12,
    cell_y=18,
    hp=0.8,
    attack_range=5.0,
    is_idle=False,
)

obs3 = Observation(
    tick=12,
    map_width=64,
    map_height=64,
    own_units=(),
    enemy_units=(moved_enemy,),
)

memory.update(obs3)

assert memory.last_seen_enemies[42] == moved_enemy
assert memory.last_seen_ticks[42] == 12

# A new battle should start with empty memory
new_memory = TeacherMemory()

assert new_memory.last_seen_enemies == {}
assert new_memory.last_seen_ticks == {}

print("TeacherMemory test passed!")