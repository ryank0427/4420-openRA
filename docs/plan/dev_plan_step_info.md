# Development plan

## 3: Battles

### 3.1 Scenario spec, unit costs and validator
- **SC**:
  - Scenario includes fields for squads, objectives, and terrain.
  - units.COSTS has in game cost for every unit
  - validate.validate rejects Scenarios that would cause errors
- **Files:** battle/scenario.py, battle/units.py, battle/validate.py, battle/oramap.py.
- **Functions:** Scenario, UnitSpec, COSTS, army_cost, validate
- **Dependencies:** None
- **Notes:**
  - Move oramap.py's _check_bounds checks into validate

### 3.2 Battle environment and rewards
- **SC:** 
  - Battles played through BattleEnv on a live server end in a win, loss or draw. 
  - Rewards rank wins above draws above losses
  - Margin of victory should somehow be included in scoring reward so a dominant victory is valued over a close win
  - Each battle's summary includes draws, units lost and invalid actions.
- **Files:** battle/env.py, battle/rewards.py, core/types.py, core/live_client.py.
- **Functions:** BattleEnv.__init__, BattleEnv.reset, BattleEnv.step, BattleStep, RewardWeights,
  step_reward.
- **Dependencies:** None
- **Notes:**
  - step calls client.step(commands, ticks_per_step), scores the step with step_reward, and ends on
    observation.done (win or lose from observation.result) or as a draw at max_steps.
  - Enemies that retreat into fog are currently incorrectly recorded as dead. The server's raw
    observation (LiveGameClient.last_raw) has more information, but Observation access this info. Add what
    the rewards need to Observation and _convert in live_client.py.
  - EpisodeSummary needs draw, units lost and invalid actions for 5.3, A new type BattleSummary in env could pass them there

### 3.3 Scenario load and save
- **SC:**
  - .yaml files with all relevant Scenario data can be loaded into project and saved from project
- **Files:** battle/presets.py, some new folder to store scenario .yaml files
- **Functions:** load_preset, save_preset, PRESETS_DIR.
- **Dependencies:** 3.1 for Scenario formatting and validation before loading


### 3.4 Map generator (terrain)
- **SC:**
  - maps with terrain such as trees or lakes can be generated
- **Files:** battle/oramap.py.
- **Functions:** write_oramap, map_bin, map_yaml.
- **Dependencies:** 3.1 for Terrain added to Scenario formatting

### 3.5 Scenario generator
- **SC:** 
  - large quantities of random scenarios can be created following set criteria in GeneratorOptions
  - allows option to balance randomly selected teams based on their total cost so battles can be more fair while maintaining troop variety
- **Files:** battle/generator.py.
- **Functions:** GeneratorOptions, generate.
- **Dependencies:** 3.1 for Scenario formatting and army_cost, 3.4 for terrain generation capabilities
- **Notes:**
  - Scenarios with multiple squads will be needed in the future but can be ignored until later in development
  - The roster weights are placeholders and the majority of other values may need to be tuned before large scale training



## 4: Squads

### 4.1 Squad tracker
- **SC:** 
  - every unit is part of exactly 1 squad
  - a unit will not change slots within a squad
  - can add and remove units from a squad
  - can create and delete squads
  - determines which enemies are relevant to which friendly squads
- **Files:** squads/tracker.py.
- **Functions:** SquadTracker.update, squads, own_slots, enemy_slots.
- **Dependencies:** 3.1 for squad membership in Scenario
- **Notes:**
  - decide how long to track enemy units within a squad after the last time they were seen alive
  - decide a maximum number of units per squad and how to handle additional units
    - example: a player has one squad at max squad size and produces another unit
    - ^should that unit be in a squad alone?
    - ^^should the existing squad split into 2 smaller squads?

### 4.2 Squad manager
- **SC:** 
  - a battle containing 2 squads controlled by provides the correct information from Observation to each squad
  - both squads can perform actions during the same step in a single command
  - a single policy is used by both squad agents without issue
- **Files:** squads/manager.py, core/interfaces.py, core/runner.py, battle/env.py.
- **Functions:** SquadManager.__init__, SquadManager.act, SquadManager.make_memory (to add), a hook such as
  Agent.start_battle(scenario) (to add).
- **Dependencies:** 4.1 needed since the manager's memory contains the squad tracker
- **Notes:**
  - Agent has no way to be told the scenario before play, and the manager needs the starting squads. Add the hook
    to Agent, and call it from run_episode and BattleEnv before make_memory.
  - The manager's memory holds the tracker and one memory per squad, each made by that squad's agent.
  - Each step: give each squad's agent a view of only its squad and tracked enemies, collect its order, drop orders for
    units outside the squad, and merge everything into one action.

### 4.3 Squad action and codec
- **SC:** 
  - every kind of SquadAction turns into valid commands for the right units
- **Files:** squads/action.py.
- **Functions:** SquadVerb, SquadAction, ALL_UNITS, SquadCodec.to_commands.
- **Dependencies:** 4.1 since squad slots must be implemented first
- **Notes:**
  - SquadCodec.to_commands(action, state) turns slot numbers into actor ids, which only the tracker knows. Give the codec the tracker
  - no dependency blocks creating encode and decode here but, it is included with similar related tasks in a later step

### 4.4 Objectives
- **SC:** 
  - every ObjectiveKind gives a clear instruction text
  - each squad's objective is read from its Scenario
- **Files:** squads/objectives.py.
- **Functions:** ObjectiveKind, Objective, instruction_text.
- **Dependencies:** 3.1 for objective field in Scenario
- **Notes:** 
  - instruction_text gives the plain-text instruction a VLA reads

## 5: Agent evaluation

### 5.1 Suite load and save
- **SC:** 
  - a suite can be loaded and run from a folder
  - a suite can be saved to a folder
- **Files:** eval/suite.py, some folder to store suites
- **Functions:** Suite, load_suite.
- **Dependencies:** 3.3 to load/save Scenarios within Suite
- **Notes:** 
  - a suite's configuration should not be able to change after being loaded

### 5.2 Suite mode for the runner
- **SC:** 
  - play_suite plays every scenario in a suite the given number of times
  - record which suite, scenario and repeat each result came from for comparison in 5.3
- **Files:** eval/suite.py.
- **Functions:** play_suite.
- **Dependencies:** 5.1 to load the suite being run,  3.2 to have a battle result
- **Notes:**
  - play_suite(agent, suite, repeats) has no game client to play on. Add one as a parameter, or open a server the way
    battle/view.py's _open_server does.
  

### 5.3 Agent performance comparator
- **SC:** 
  - compare reports win rates with ranges and paired results on matching battles
- **Files:** eval/compare.py.
- **Functions:** compare.
- **Dependencies:** 5.2 for its recorded result formatting
- **Notes:**
  - more in depth comparison can be added easily aftr completing 5.3 at any future point

## 6: Teacher agent (for squads)

### 6.1 Teacher memory
- **SC:** 
  - agent can remember an enemy exist on the step after they retreat out of sight
- **Files:** agents/teacher.py.
- **Functions:** TeacherMemory.update.
- **Dependencies:** None
- **Notes:**
  - Build memory only from observations
  - Key it by actor id, not slot, so it stays correct when units move between squads.
  - run_episode calls memory.update(observation) before every act

### 6.2 Initial teacher heuristic
- **SC:** 
  - the teacher plays complete battles on the live server through the squad manager without issue
  - A heuristic that implements some type of reasonable strategy is able to accurately assess a variety of different game state
- **Files:** agents/teacher.py, agents/__init__.py.
- **Functions:** Teacher.__init__, Teacher.act, AGENT_NAMES, make_agent.
- **Dependencies:** 6.1, 4.3, 4.4
- **Notes:**
  - The decision-making heuristic function goes here
  - Read the objective from the squad's memory, so a captain agent can change it later
  - Write decisions as an internal choice of verb, unit, target and point, then convert it to a SquadAction last

### 6.3 Tune the teacher heuristic to usually win
- **SC:** 
  - the heuristic function must be improved until this agent can win reasonably more often than it loses
    - if this agent is unable to frequently make good decisions, it will not be able to generate sufficient training data to promotes good decisions for the VLA
- **Files:** agents/teacher.py.
- **Functions:** Teacher.act.
- **Dependencies:** 6.2, 5.2, 5.3
- **Notes:**
  - The teacher's gameplay style becomes the VLA's gameplay style
    - more aggressive or more conservative teacher heuristic could be made at a future point
  - a small script that tunes heuristic checks and parameters for comparison in a given Suite could be an option if manually tuning a winning teacher agent is going poorly

## 7: Game data encoding

### 7.1 Image renderer
- **SC:** 
  - a human recognizable image representation of the current game state can be generated
  - image size can be configurable? - maybe aspect ratio needs to be chosen and set
- **Files:** render/views.py, core/live_client.py, pyproject.toml.
- **Functions:** ViewSpec, render.
- **Dependencies:** 4.1? - maybe for squad locations, 3.4 for terrain
- **Notes:**
  - image library needs to be added to uv
  - Observation has no terrain or fog. The raw observation's spatial_map has both 
  - Plan for an extra input saying which units are in the squad being drawn, and where to centre the view. Pass the
    full Observation, not a squad's narrowed view, so other squads can be drawn too.

### 7.2 Squad observation encoding
- **SC:** 
  - every observation encodes to exactly STATE_SIZE numbers in a set layout
- **Files:** render/state_vector.py, render/views.py.
- **Functions:** STATE_SIZE, state_vector, render, instruction_text (from 4.4).
- **Dependencies:** 7.1, 4.1 for squad slots, 4.4 for instruction_text

### 7.3 Squad action encoding and decoding
- **SC:** 
- every action survives encoding and decoding
- **Files:** squads/action.py.
- **Functions:** encode, decode.
- **Dependencies:** 4.3.

## Phase 8: Recorder

### 8.1 Store all relevant data at each step as an agent plays
- **SC:** 
  - a recorded run holds every step's observation, action, label, reward, squad and agent, and every
    battle's scenario, summary and format versions. Reading it back, every stored action decodes to the action that was
    played.
- **Files:** *new*, src/openra_agent/record/recorder.py.
- **Functions:** *new*, a Recorder and a recording wrapper around each squad's agent.
- **Dependencies:** 3.2, 4.2, 7.2, 7.3, 6.3
- **Notes:**
  - Capture each squad's action before the codec. run_episode's on_step only sees commands after the codec,
    merged across squads, and a squad action can't be rebuilt from them.

### 8.2 Analyze recorded data
- **SC:** 
  - add sorting, searching, or calculation tools based on what information from the data seems most important to find
- **Files:** *new*, src/openra_agent/record/ alongside the recorder.
- **Functions:** *new* any relevant analysis tools
- **Dependencies:** 8.1.
- **Notes:** what's needed isn't decided yet. Sorting and searching episodes, and checking a recording's mix of
  battles, are likely starting points.

## 9: VLA agent (for squads)

### 9.1 Not yet planned


