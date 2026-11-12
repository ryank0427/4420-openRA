# Project Folders Overview
Excluding any new tests, I believe the remainder of the project's development will be inside src/openra_agent
This is a navigational aid to track the utility/role of each file and directory in src/openra_agent
### agents/: decides what action should be taken by a squad in game based on the current observation and its memory
- attack_nearest.py: always attacks nearest enemy or moves towards them if they are out of attacking range
- random.py: chooses a random action, if choosing to move, moves towards a random position on the map
- teacher.py(outline only): a more complex heuristic agent that makes decisions resembling an intelligent player
  - this agent will need to win at least >50% of the time for this component to be a success
  - the data recorded from this agent's play will be used as the first step of training the VLA agent

### battle/: prepares a fight, loads it to the server, and evaluates how it's going/how it went
- env.py(outline only): wrappers for communicating with the game client
- examples.py: temporary file that generates a Scenario for testing
- generator.py(outline only): creates varied random Scenarios for agents to begin battling from during training
- oramap.py: tool that converts a Scenario into bytes for the game client (LiveGameClient)
- presets.py(outline only): loads and saves Scenarios for putting an agent in a specific situation
- rewards.py(outline only): calculates the reward value for a given step
- scenario.py: describes the starting state of a single battle
  - current implementation was minimum necessary to complete all the live battle testing
  - additional fields such as locations of trees or an objective from the Captain agent can be added in future
- units.py(outline only): defines unit names and costs within game and calculates the total cost of a group of units
- validate.py(outline only): checks if a given Scenario has values that would cause a server error 
  - example: a unit outside the map
- view.py: temporary file that prints battle information for testing purposes until the recorder is created

### core/: contains shared definitions to standardize data types across the rest of the folders in src/openra_agent
- config.py: loads settings from congfigs/local.yaml and/or congfigs/default.yaml
- interfaces.py: defines multiple shared interfaces
  - CommandsAction and CommandsCodec are placeholders until specific versions for the Squad, Economy, and Captain agents are needed
- live_client.py: communicates with the server directly
- provenance.py: records information about a given run including the device and github status to help with troubleshooting
- runner.py: contains a function to run an episode with 1 battle
- types.py: defines data types used for all game related features

### eval/: measures how well an agent can perform
- compare.py(outline only): compares the performance of 2 different agents who completed a number of episodes under identical circumstances
- suite.py(outline only): tools to allow the creation of a series of specific scenarios for comparing agents

### render/: converts game state into format for VLA inputs
- state_vector.py: converts Observation into a representative vector
- views.py: converts Observation into a representative image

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
- action.py(outline only): defines what a squad can do, includes action encoding/decoding and conversion SquadAction->Command
- manager.py(outline only): wraps Agent to manage information flow in/out of each squad
  - example: 2 squads decide to take 2 different actions that must be combined into a single Command for the game
  - example: a squad does not need the portion of the observation containing the health of units in a different squad
- objectives.py(outline only): defines objectives given from captain agent to a given squad
- tracker.py(outline only): tracks and updated which squad each unit is a part of
  - units are assigned a 'slot' on the squad so their information stays at the same input nodes of the VLA across each step
