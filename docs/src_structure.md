# Project Folders Overview
Excluding any new tests, I believe the remainder of the project's development will be inside src/openra_agent
This is a navigational aid to track the utility/role of each file and directory in src/openra_agent
### agents/: decides what action should be taken by a squad in game based on the current observation and its memory
- attack_nearest.py: always attacks nearest enemy or moves towards them if they are out of attacking range
- random.py: chooses a random action, if choosing to move, moves towards a random position on the map
- teacher.py: a heuristic squad agent whose recorded battles will be the first data the VLA agent trains on
  - tuned on tune_v1; on eval_v1 it wins 66% and beats AttackNearest
  - TeacherSettings holds the values tuning can change
### battle/: prepares a fight, loads it to the server, and evaluates how it's going/how it went
- env.py: plays one battle step by step on a game client, scores each step, and summarizes the battle
  - play_battle calls agent.reset, then agent.start_battle, then agent.make_memory, like run_episode
- examples.py: temporary file that generates a Scenario for testing
- generator.py: creates varied random Scenarios for agents to begin battling from during training
- oramap.py: tool that converts a Scenario into bytes for the game client (LiveGameClient)
- parallel.py: plays many battles at once, one worker process per game session
- presets.py: loads and saves Scenarios as .yaml files for putting an agent in a specific situation
- rewards.py: calculates the reward value for a given step
- scenario.py: describes the starting state of a single battle
- terrain.py: describes trees and water on map + generates random terrain for generated battles
- units.py: defines unit names and costs within game and calculates the total cost of a group of units
- validate.py: checks if a given Scenario has values that would cause a server error 
  - example: a unit outside the map
- view.py: temporary file that prints battle information for testing purposes until the recorder is created

### core/: contains shared definitions to standardize data types across the rest of the folders in src/openra_agent
- config.py: loads settings from congfigs/local.yaml and/or congfigs/default.yaml
- interfaces.py: defines multiple shared interfaces
  - CommandsAction and CommandsCodec are placeholders until specific versions for the Squad, Economy, and Captain agents are needed
- live_client.py: communicates with the server directly
- provenance.py: records information about a given run including the device and github status to help with troubleshooting
- runner.py: contains a function to run an episode with 1 battle; calls agent.reset, then agent.start_battle, then agent.make_memory
  - Agent.reset() then Agent.start_battle() then Agent.make_memory()
- types.py: defines data types used for all game related features

### eval/: measures how well an agent can perform
- compare.py: compares 2 agents' results on the same suite: win/draw/loss with ranges, paired results, split by tag
- mixes.py: creates a mix of battles agents can be evaluated on
- run.py: plays a suite with a named agent and saves the results in a run folder in data/runs/
- suite.py: saves and loads a fixed set of scenarios for comparing agents on the same battles
  - each suite is a folder in configs/suites/
  - each suite folder has a suite.yaml with its settings and a folder of Scenarios in the suite
  - stores a hashed fingerprint of settings to ensure compared results are from the same suite
  - play_suite plays every battle a number of times in parallel and returns the battles' results

### record/: records what a squad agent sees and does each step, as training data for the VLA
- recorder.py: records battles as they're played
  - each battle is a folder in its run folder's episodes/, with episode.json and steps.jsonl.gz
- serialize.py: turns battle related data into json and back
- stats.py: summarizes recorded runs to ensure quality data before training

### policies/: the VLA's dataset, training and checks; the only folder that imports LeRobot
- export.py: turns recorded runs into a LeRobot dataset, one frame per squad step
- train.py: fine-tunes SmolVLA on a dataset with lerobot-train, with fixes for Windows
- check.py: evaluate how often a trained model's actions match the teacher's labels on battles it didn't train on
- agent.py: VLAAgent plays a trained checkpoint as a squad agent, from the same inputs it trained on
  - make_agent("vla:<checkpoint>") wraps it in SquadManager(skip_repeats=True)
- choose.py: picks a training run's best checkpoint by playing each on val_v1

### render/: converts game state into format for VLA inputs
- inputs.py: squad_inputs gives the state vector, both images and the instruction for a squad's view
- state_vector.py: converts a squad's view into 32 numbers
- views.py: draws a squad's view as an image of the whole map or of the area around the squad

### server/: builds and runs game servers
- build.py: builds server image and applies patches
- pool.py: runs and manages a pool of containers on neighboring ports with several game sessions each
- smoke.py: contains 4 different stress tests for live servers for troubleshooting server errors
  - tier 1 tries running a single battle
  - tier 2 tries running battles in parallel for a couple of minutes
  - tier 3 is similar to tier 2 except kills a container while running to test if the pool can replace it successfully
  - a final test "races" runs about 5x the usual number of concurrent sessions to try to force a race condition if possible
  - stop.py: allows the command "uv run oa stop" to stop all running project processes in the case of an error

### squads/: layer containing features specific to squad implementation
- action.py: defines what a squad can do turns it into Commands
- manager.py: SquadManager wraps one Agent to manage information flow in/out of each squad
  - uses a single policy to make decisions for each individual squad
- objectives.py: defines objectives given from captain agent to a given squad, and the instruction text a VLA reads
- observation.py: defines the portion of the battle's Observation relative to a given squad
- tracker.py: SquadTracker tracks which squad each of our units is in, and which enemies each squad tracks
