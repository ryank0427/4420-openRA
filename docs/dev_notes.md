## Useful Commands
- uv sync --locked --extra cpu	
  - syncs local python env with project
- uv run oa config
  - shows current settings
- uv run oa battle
  - runs 1 battle and prints the result
- uv run oa stop
  - terminate all running project processes

## Features Ready for Development
- Small scale battle scenario generator: battle/generator.py
- Observation->Image converter for VLA inputs: render/view.py
- Standardize agents to follow the same format in core/interfaces.py, current implementation will cause error with .update and .make_memory
- build components in squad directory for squad agents
- Create battle->record->evaluate pipeline for agents
- definitely more I'm not thinking of


## Potential Issues
- Server Patch 0005: someone reported protoc skip didn't stop crashes on arm64
- Engine Patch 0005: slows performance waiting on locked map file
- 2v2 battles not supported, adding a patch for this feature could be done
  - Not worth looking into until 1v1 agents can be successfully made
- built-in enemy AIs reportedly have issues across many versions, not yet tested
- bug having to do with observing fog exists somewhere in this project (not openRA or openRA-RL)
- health is not an accurate representation of if a server is having an issue or not


