"""Step 4.4: every objective kind gives a clear instruction text."""

import pytest

from openra_agent.squads.objectives import (
    DEFAULT_OBJECTIVE,
    INSTRUCTIONS,
    Objective,
    ObjectiveKind,
    instruction_text,
)

EVERY = [Objective(kind, *position) for kind in ObjectiveKind for position in ((), (10, 12))]


@pytest.mark.parametrize("objective", EVERY, ids=str)
def test_every_kind_with_or_without_a_position_has_a_sentence(objective):
    text = instruction_text(objective)
    assert text and text[0].isupper() and text.endswith(".")
    assert not any(character.isdigit() for character in text)  # positions come from the state and images


def test_every_instruction_is_different_and_says_whether_theres_a_marker():
    texts = [instruction_text(objective) for objective in EVERY]
    assert len(set(texts)) == len(EVERY) == len(INSTRUCTIONS)
    for objective, text in zip(EVERY, texts, strict=True):
        assert ("objective marker" in text) == objective.has_position


def test_the_position_doesnt_change_the_text():
    assert instruction_text(Objective(ObjectiveKind.ATTACK, 3, 4)) == instruction_text(
        Objective(ObjectiveKind.ATTACK, 30, 20)
    )


def test_the_default_objective_reads_as_a_hunt():
    assert instruction_text(DEFAULT_OBJECTIVE) == "Find and attack the enemy."


def test_anything_else_is_a_clear_error():
    with pytest.raises(TypeError, match="needs an Objective"):
        instruction_text("attack")
    with pytest.raises(ValueError, match="no instruction for objective kind 'charge'"):
        instruction_text(Objective("charge"))
