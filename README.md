# 4420-openRA
A framework for training and evaluating agents who have small battles in [OpenRA](https://www.openra.net/) (Red Alert)

Runs pools of game servers, generates battles, records battle data at each step, and evaluates agents against each other<br>
Trains a [SmolVLA](https://huggingface.co/lerobot/smolvla_base) to control a squad of up to 5 units on battles recorded from a heuristic teacher.


## How it works
1. **Battles:** `battle/` generates random scenarios (units, terrain, fog, enemy behavior), plays them on a pool of OpenRA game servers running in Docker
2. **Squads:** `squads/` splits friendly units into groups of up to 5, Observations, actions, policies, etc. all scoped for a single squad
3. **Teacher:** `agents/teacher.py` a heuristic squad agent, tuned on its own suite of battles
4. **Recording:** `record/` saves every squad's view and the teacher's action each step.
5. **Rendering:** `render/` generates 2 images of the battle state at each step for the VLA (since game runs headless), also handles other VLA inputs
6. **Training:** `policies/` exports the recordings as a [LeRobot](https://github.com/huggingface/lerobot) dataset,
   trains SmolVLA, and plays the trained checkpoint as a squad agent.
7. **Evaluation:** `eval/` plays fixed suites of battles and compares agents with paired statistical tests.

See [docs/src_structure.md](docs/src_structure.md) for a file-by-file guide.

## Setup
Requirements: [uv](https://docs.astral.sh/uv/) and Docker
smolVLA only set up for training with nvda + Windows
openVLA custom env set up in `cluster/`, no further openVLA implementation

```
uv sync --locked --extra cpu                  # play and evaluate
uv sync --locked --extra cuda --extra vla     # also train SmolVLA
```

Copy your machine's file from `configs/machines/` into `configs/local.yaml`, then check the settings with
`uv run oa config`.

## Game Server
Battles run on a Docker image of [OpenRA-RL](https://github.com/yxc20089/OpenRA-RL) with the patches in `server/patches/`
`uv run oa server up` uses the image pinned in `configs/default.yaml`
under `server.images` for your machine's architecture, and pulls it if it isn't already on your machine.
Only an amd64 image is pinned currently, building should work on Mac without issue

### Building the image
Requirements: git and Docker
```
uv run oa server build                               # build for this machine's architecture
uv run oa server build --platform linux/arm64        # build for another architecture
uv run oa server build --push                        # also push it to server.repository and print its digest
```
1. Clones OpenRA-RL at the commit pinned in `server/pins.yaml` into `data/server-build/` and applies `server/patches/`
2. Copies the engine patches in `server/patches/openra/` into the build, which applies them to the OpenRA fork pinned in `server/pins.yaml`
3. Runs `docker build`, tagging the image `<server.repository>:<OpenRA-RL commit>-<OpenRA commit>-p<patches hash>`.
   The build takes a while

To use the new image, set it in `configs/local.yaml`:
```yaml
server:
  image: <tag of image you built>
```


## Usage
```
uv run oa server up                                   # start the game server pool
uv run oa battle                                      # play one battle
uv run oa eval --agent teacher --suite eval_v1        # evaluate an agent on a suite
uv run oa compare data/runs/<baseline> data/runs/<candidate>
uv run oa record --agent teacher --each 10            # record teacher battles
uv run --no-sync oa export data/runs/<record run> --name NAME
uv run --no-sync oa train --dataset NAME
uv run oa server down
```

More commands are in [docs/useful_commands.md](docs/useful_commands.md).

## Tests
```
uv run --locked pytest -q                  # offline
uv run --locked pytest tests/live --live -q   # needs a running server
```

## Project Structure

```
4420-openRA/
├── src/openra_agent/
│   ├── cli.py                  # CLI entry point (oa command)
│   ├── agents/                 # Squad agents: teacher, AttackNearest, random
│   ├── battle/                 # Scenarios, terrain, rewards, playing battles in parallel
│   ├── core/                   # Shared types, config loading, game client
│   ├── eval/                   # Evaluation suites, running agents, paired comparisons
│   ├── policies/               # LeRobot export, SmolVLA training, checkpoint choice, VLA agent
│   ├── record/                 # Recording battles as training data
│   ├── render/                 # Squad views as images, state vector, instruction
│   ├── server/                 # Building and running the game server pool
│   └── squads/                 # Squad actions, observations, tracking, objectives
├── server/
│   ├── pins.yaml               # OpenRA and OpenRA-RL commits the server is built from
│   ├── patches.md              # What each patch fixes
│   └── patches/                # Patches to OpenRA-RL (and openra/ for the engine)
├── configs/
│   ├── default.yaml            # Default settings
│   ├── local.yaml              # This machine's settings
│   ├── machines/               # Settings for each machine
│   ├── scenarios/              # Hand-made preset battles
│   └── suites/                 # Fixed battle sets for evaluation
├── cluster/openvla/            # Separate environment for OpenVLA
├── tests/                      # Offline tests (tests/live needs a running server)
├── docs/                       # Command reference and file-by-file guide
├── .github/workflows/          # CI tests
└── pyproject.toml              # Package, dependencies and tool settings
```

## Results
SmolVLA agent was trained from a dataset of ~190,000 total steps across 2400 different battles played by the teacher<br>
Improvement stagnated after the first 25,000 steps so training was stopped
Results on the eval_v1 suite - 100 generated battles each played twice on different seeds

| Agent | Win | Draw | Lose |
|---|---|---|---|
| Teacher (heuristic) | 131 (66%) | 0 | 69 |
| **SmolVLA (after learning from 25,000 steps)** | **114 (57%)** | **1** | **85** |
| AttackNearest (baseline) | 90 (45%) | 50 | 60 |

The VLA learned only from the teacher's recordings. It finds and fights hidden enemies under fog, which the
AttackNearest baseline can't, but still falls just short of the teacher

## Why A Squad Agent?
The squad agent is meant to be one of 3 total models that make up a single Red Alert player <br>


1) Squad Agent - Controls actions of a single group of units (a squad of units)
    - Controls micro decisions on an individual unit level
        - ex: unit positioning, which units attack, who they attack
    - skill focus: learning micro-tactics to win small scale battles
        - ex: eliminating a group of enemies
2) Economy Agent - Controls how money is spent
    - Chooses where to place buildings
    - Controls queue of what building and units are being produced
    - Balances investing in profit vs power
3) Captain Agent - Controls actions of the army as a whole
    - Gives squads an objective to follow, such as defending a certain location or searching a general area for enemies
        - Allows for learning macro combat strategies such as sandwiching enemies between 2 squads
    - Requests which troops should be produced by the Economy Agent


   

## License
This repository is licensed under the GNU General Public License v3.0 or later; see [LICENSE](LICENSE).

The patches in `server/patches/` modify [OpenRA](https://github.com/OpenRA/OpenRA)
(Copyright (c) The OpenRA Developers and Contributors) and
[OpenRA-RL](https://github.com/yxc20089/OpenRA-RL), both licensed under the GPL-3.0.


## Acknowledgements
- [OpenRA](https://www.openra.net/): the open-source game engine
- [OpenRA-RL](https://github.com/yxc20089/OpenRA-RL): the RL server around OpenRA. The game
  server here is built from it, with the patches in `server/patches/`
- [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0): dataset format and training
- [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (Apache-2.0): the base model fine-tuned here

The following statements apply only to code added by ryank0427: <br>
The majority of code within `tests/` as written with the assistance of Claude Opus 5.5 <br>
Opus 5.5 was also used to add type/value validation checks to nearly every applicable component upon their completion


