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

## Evaluation Commands
- uv run oa server up
  - starts the pool both commands below play on
- uv run oa eval --agent teacher --suite eval_v1
  - plays every battle of a suite with an agent (2 repeats by default) and saves the results to data/runs/
  - --repeats N: times each battle is played
  - --label NAME: the agent's name in the results, for telling versions apart
  - --pool NAME: which running pool to play on (default: main)
  - --url URL: play on one server instead of a pool; repeat it for more workers
  - --seed N: the agent's seed; battle seeds come from the suite
- uv run oa compare data/runs/<baseline run> data/runs/<candidate run>
  - compares 2 agents' results on the same suite
  - takes run folders from oa eval, or their results.jsonl files
  - refuses results from different suites or settings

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
- uv run --no-sync oa export data/runs/<record run> [more runs] --name NAME
  - turns recorded runs into a LeRobot dataset in data/datasets/NAME/
- uv run --no-sync oa train --dataset NAME --batch-size 16 --precision bf16
  - fine-tunes SmolVLA into data/train/; --steps (30000) and --save-every (5000) set its length
  - batch size, workers and precision default to the vla settings in config
- uv run --no-sync oa vla-check --checkpoint <run>/lerobot/checkpoints/<step>/pretrained_model --dataset holdout
  - how often a checkpoint's actions match the labels of battles it didn't train on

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


