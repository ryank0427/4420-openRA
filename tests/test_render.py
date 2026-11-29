from openra_agent.render.views import render, ViewSpec
from openra_agent.core.types import Observation, Unit

# Create a sample game observation
own_unit = Unit(1, "tank", 5, 5, 1.0, 5.0, True)
enemy_unit = Unit(2, "tank", 20, 15, 1.0, 5.0, True)

observation = Observation(
    tick=0,
    map_width=32,
    map_height=24,
    own_units=(own_unit,),
    enemy_units=(enemy_unit,),
)

# Render the image
image = render(observation, ViewSpec("full", 256))

# Test image dimensions
assert image.size == (256, 256)

# Test friendly unit color
assert image.getpixel((44, 58)) == (0, 0, 255)

# Test enemy unit color
assert image.getpixel((164, 165)) == (255, 0, 0)

# Test an empty battlefield
empty_observation = Observation(
    tick=0,
    map_width=32,
    map_height=24,
    own_units=(),
    enemy_units=(),
)

empty_image = render(empty_observation, ViewSpec("full", 256))

assert empty_image.size == (256, 256)
assert empty_image.getpixel((128, 128)) == (255, 255, 255)

# Test a cropped view
cropped_image = render(observation, ViewSpec("local", 256, 12))

assert cropped_image.size == (256, 256)

# Friendly unit (5, 5) should be outside the cropped area
assert cropped_image.getpixel((0, 0)) == (255, 255, 255)

# Enemy unit (20, 15) should appear in the cropped view
assert cropped_image.getpixel((224, 202)) == (255, 0, 0)

# A crop containing no units should be completely white
outside_image = render(
    Observation(
        tick=0,
        map_width=32,
        map_height=24,
        own_units=(Unit(3, "tank", 0, 0, 1.0, 5.0, True),),
        enemy_units=(),
    ),
    ViewSpec("local", 256, 12),
)

assert outside_image.getpixel((128, 128)) == (255, 255, 255)

# Test health bars
damaged_unit = Unit(3, "tank", 5, 5, 0.5, 5.0, True)

health_observation = Observation(
    tick=0,
    map_width=32,
    map_height=24,
    own_units=(damaged_unit,),
    enemy_units=(),
)

health_image = render(health_observation, ViewSpec("full", 256))

# Left half of health bar should be green
assert health_image.getpixel((41, 48)) == (0, 128, 0)

# Right half should be gray
assert health_image.getpixel((47, 48)) == (128, 128, 128)

# Test enemy health bar
damaged_enemy = Unit(4, "tank", 20, 15, 0.5, 5.0, True)

enemy_observation = Observation(
    tick=0,
    map_width=32,
    map_height=24,
    own_units=(),
    enemy_units=(damaged_enemy,),
)

enemy_image = render(enemy_observation, ViewSpec("full", 256))

# Half green, half gray
assert enemy_image.getpixel((161, 155)) == (0, 128, 0)
assert enemy_image.getpixel((167, 155)) == (128, 128, 128)

# Test different unit shapes
infantry = Unit(5, "infantry", 5, 5, 1.0, 5.0, True)
tank = Unit(6, "tank", 20, 15, 1.0, 5.0, True)

shape_observation = Observation(
    tick=0,
    map_width=32,
    map_height=24,
    own_units=(infantry,),
    enemy_units=(tank,),
)

shape_image = render(shape_observation, ViewSpec("full", 256))

# Infantry is a circle, so its corner should be white
assert shape_image.getpixel((40, 54)) == (255, 255, 255)

# Tank is a square, so its corner should be red
assert shape_image.getpixel((160, 161)) == (255, 0, 0)

# Test squad-centered view
squad_image = render(
    observation,
    ViewSpec("squad", 256, 12, 20, 15)
)

# Enemy unit at (20, 15) should appear near the center
assert squad_image.getpixel((138, 138)) == (255, 0, 0)

# Friendly unit at (5, 5) should be outside the view
assert squad_image.getpixel((0, 0)) == (255, 255, 255)

print("Image renderer tests passed!")
