## Useful Commands
- uv sync --locked --extra cpu	
  - syncs local python env with project
- uv run oa config
  - shows current settings
- uv run oa battle
  - runs 1 battle and prints the result
- uv run oa stop
  - terminate all running project processes


## Potential Issues
- Engine Patch 0005: slows performance waiting on locked map file
- 2v2 battles not supported, adding a patch for this feature could be done
  - Not worth looking into until 1v1 agents can be successfully made
- bug having to do with observing fog exists somewhere in this project (not openRA or openRA-RL)
- health is not an accurate representation of if a server is having an issue or not
- enemy AI bots from openRA just stand there for these small scale battles
  - hunt and hold lua script controls them for small scale battles
  - battle tactics used by openRA bots may be more advanced, look into before training


