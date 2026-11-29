## Useful Commands
- uv sync --locked --extra cpu	
  - syncs local python env with project
- uv run oa config
  - shows current settings
- uv run oa battle
  - runs 1 battle and prints the result
- uv run oa stop
  - terminate all running project processes
- uv run ruff format
  - auto formats written code

## Testing Commands
#### Offline Tests
- uv run --locked pytest -q

#### Live Tests
- uv run oa server up --set server.pool.base_port=8000
- uv run --locked pytest tests/live --live -q
- uv run oa server down

## SmolVLA ( through LeRobot)
- uv sync --locked --extra cuda --extra vla
  - only currently set up for windows pc

## OpenVLA
- uv sync --directory cluster/openvla --locked
  - has its own env to avoid dependency version conflicts with SmolVLA
  - only currently set up for windows pc
- uv run --directory cluster/openvla --locked python -c "from huggingface_hub import snapshot_download; snapshot_download('openvla/openvla-7b')"
  - downloads the model
- uv run --directory cluster/openvla --locked python <script>
  - run files within OpenVLA env

## Potential Issues
- Engine Patch 0005: slows performance waiting on locked map file
- 2v2 battles not supported, adding a patch for this feature could be done
  - Not worth looking into until 1v1 agents can be successfully made
- health is not an accurate representation of if a server is having an issue or not
- enemy AI bots from openRA just stand there for these small scale battles
  - hunt and hold lua script controls them for small scale battles
  - battle tactics used by openRA bots may be more advanced, look into before training


