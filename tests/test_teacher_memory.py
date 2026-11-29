"""Step 6.1: the teacher's memory, built only from observations and keyed by actor id."""

from openra_agent.agents.teacher import TeacherMemory
from openra_agent.core.types import Observation, Unit
from openra_agent.squads.tracker import FORGET_AFTER


def unit(actor_id: int, x: int = 10, y: int = 15, hp: float = 1.0, unit_type: str = "e1") -> Unit:
    return Unit(actor_id, unit_type, x, y, hp, 5.0, False)


def observe(own=(), enemy=(), kills=0) -> Observation:
    return Observation(10, 64, 64, tuple(own), tuple(enemy), kills_cost=kills, deaths_cost=0)


def test_an_enemy_is_remembered_the_step_after_it_leaves_sight_and_updated_when_seen_again():
    memory = TeacherMemory()
    memory.update(observe(enemy=[unit(42)]))
    assert memory.remembered() == []  # in sight, so not "remembered"
    memory.update(observe())
    assert [seen.unit for seen in memory.remembered()] == [unit(42)] and memory.remembered()[0].step == 1
    moved = unit(42, 12, 18, hp=0.8)
    memory.update(observe(enemy=[moved]))
    assert memory.enemies[42].unit == moved and memory.remembered() == []


def test_an_enemy_unseen_for_forget_after_steps_is_forgotten():
    memory = TeacherMemory()
    memory.update(observe(enemy=[unit(42)]))
    for _ in range(FORGET_AFTER - 1):
        memory.update(observe())
    assert 42 in memory.enemies
    memory.update(observe())
    assert memory.enemies == {}


def test_an_enemy_known_dead_is_forgotten_at_once():
    memory = TeacherMemory()
    memory.update(observe(enemy=[unit(42), unit(43, unit_type="1tnk")], kills=0))
    memory.update(observe(enemy=[], kills=700))  # the tank's cost: only it died; the rifleman walked off
    assert set(memory.enemies) == {42}


def test_most_recently_seen_comes_first():
    memory = TeacherMemory()
    memory.update(observe(enemy=[unit(1), unit(2)]))
    memory.update(observe(enemy=[unit(2)]))
    memory.update(observe())
    assert [seen.unit.actor_id for seen in memory.remembered()] == [2, 1]
    memory.forget(2)
    assert [seen.unit.actor_id for seen in memory.remembered()] == [1]


def test_our_units_that_lost_health_this_step_are_hurt():
    memory = TeacherMemory()
    memory.update(observe(own=[unit(1), unit(2)]))
    assert memory.hurt == set()
    memory.update(observe(own=[unit(1, hp=0.5), unit(2), unit(3, hp=0.2)]))  # 3 is new, not hurt
    assert memory.hurt == {1}
    memory.update(observe(own=[unit(1, hp=0.5)]))
    assert memory.hurt == set()


def test_a_new_battle_starts_with_empty_memory():
    memory = TeacherMemory()
    assert (memory.enemies, memory.focus, memory.destination, memory.visited, memory.order) == (
        {},
        None,
        None,
        set(),
        None,
    )
