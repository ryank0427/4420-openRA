"""C18's squad_inputs, built in C21: one function makes the state, both images and the instruction."""

from openra_agent.core.types import Unit
from openra_agent.render.inputs import input_formats, squad_inputs
from openra_agent.render.state_vector import STATE_SIZE, state_vector
from openra_agent.render.views import IMAGE_SIZE, MAP_VIEW, TACTICAL_VIEW, render
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import SquadObservation


def test_squad_inputs_holds_the_state_both_images_and_the_instruction():
    own = Unit(1, "e1", 5, 6, 0.8, 5.0, False)
    view = SquadObservation(
        1,
        40,
        30,
        (own,),
        (),
        own_slots=(own, None, None, None, None),
        enemy_slots=(None,) * 5,
        remembered=(None,) * 5,
        objective=Objective(ObjectiveKind.ATTACK, 20, 15),
    )
    inputs = squad_inputs(view)
    assert inputs.state == state_vector(view) and len(inputs.state) == STATE_SIZE
    assert inputs.map_image.tobytes() == render(view, MAP_VIEW).tobytes()
    assert inputs.tactical_image.tobytes() == render(view, TACTICAL_VIEW).tobytes()
    assert inputs.map_image.size == inputs.tactical_image.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert inputs.instruction == "Attack the enemy at the objective marker."


def test_the_formats_name_every_version_a_model_depends_on():
    assert input_formats() == {"state": 1, "image": 1, "objective": 1, "action": 1}
