# Major Project Components
<h4>
Splits major components into their main features for tracking progress<br>
Add "- complete" or "- in progress" at the end of a line to update that feature's current development status
</h4>
<h4>
Currently, the scope of this plan goes from the start of the project until the VLA agent is ready to be implemented<br>
No feature has a lower number label than another feature it depends on being made first<br>
Most features will have their dependencies completed much earlier than they appear in this order so development does not need to be done top to bottom<br>
See dev_plan_step_info.md for what each feature depends on
</h4>


1. Project setup - complete
   1. uv and project config management - complete
   2. Core framework and fake game - complete
2. Servers - complete
   1. Run a headless game server - complete
   2. Run parallel server pools - complete
3. Battles - complete
   1. Scenario spec, unit costs and validator - complete
   2. Battle environment and rewards - complete
   3. Scenario load and save - complete
   4. Map generator (terrain) -  complete
   5. Scenario generator - complete
4. Squads
   1. Squad tracker - complete
   2. Squad manager - complete
   3. Squad action and codec - complete
   4. Objectives
5. Agent evaluation
   1. Suite load and save - in progress
   2. Suite mode for the runner
   3. Agent performance comparator
6. Teacher agent (for squads)
   1. Teacher memory
   2. Initial teacher heuristic
   3. Tune the teacher heuristic to usually win
7. Game data encoding
   1. Image renderer
   2. Squad observation encoding
   3. Squad action encoding and decoding
8. Recorder
   1. Store all relevant data at each step as an agent plays
   2. Analyze recorded data
9. VLA agent (for squads)
   1. Not yet planned