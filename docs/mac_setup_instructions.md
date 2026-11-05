# Dependencies

## to check the mac:
- uname -m
    - must print arm64 (M1 or later). Intel Macs aren't supported: uv.lock has no Intel macOS packages
    - keep about 30 GB of disk free for the environment and the first image build

## to install git: 
- xcode-select --install
## check: 
- git --version  

## to install homebrew: 
- /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
- echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
- eval "$(/opt/homebrew/bin/brew shellenv)"
## check: 
- brew --version

## to install gh:
- brew install gh
## check:
- gh --version

## to install uv:
- curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
    - then open a new Terminal window so your shell can find it
## check:
- uv --version

## to install docker:
- brew install --cask docker-desktop

# Project Setup

## start docker
- open -a Docker
    - window should appear with terms of service
## check:
- docker info --format '{{.Architecture}} CPUs={{.NCPU}} Mem={{.MemTotal}}' | awk -F'Mem=' '{printf "%sMem=%.1f GB\n", $1, $2/1000000000}'
    - should see aarch64 or arm64 in the front
    - if you get an error during any of the steps after this:
      - the first thing to try is through the docker window going into docker's settings->resources->advanced and increasing memory limit to 8gb if its lower in the command above

## github setup
- gh auth login
    - choose GitHub.com, then HTTPS, and say yes to authenticating Git
    - then log into github
- git config --global user.name "name for the project"
- git config --global user.email "your email"
## check:
- gh auth status

## clone the project
- mkdir -p ~/name_of_folder_to_create_for_repo
- gh repo clone ryank0427/4420-openRA ~/name_of_folder_to_create_for_repo/4420-openRA
- cd ~/name_of_folder_to_create_for_repo/4420-openRA
## check:
- git status
## now you'll be running the rest from the name_of_folder_to_create_for_repo/4420-openRA path you should be in
## install the environment
- uv sync --locked --extra cpu
## check:
- uv lock --check
- uv run python -c "import torch; print(torch.__version__)"

## tell the project which machine this is
- cp configs/machines/mac.yaml configs/local.yaml
## check:
- uv run oa config

## run the offline tests
- uv run --locked pytest -q
  - should see 75 passed, 10 skipped
- uv run oa battle --preview
  - should see a text map in the terminal

# Game Server

## build the server image
- open -a Docker
- uv run oa server build (could take a while, maybe 15 min, not sure)
    - when its finished, a line near the bottom should say something similar to "built ghcr.io/ryank0427/openra-rl:5dadd449-8a5d2242-p80eadd8c-arm64"
      - the part after "built" (ghcr.io/ryank0427/openra-rl:5dadd449-8a5d2242-p80eadd8c-arm64 in the example above) is your IMAGE_NAME in the next steps
## check:
- docker image inspect --format '{{index .Config.Labels "openra-agent.patches-sha256"}}' IMAGE_NAME
- uv run python -c "from openra_agent.server.build import all_patches_hash; print(all_patches_hash())"
    - both should print the same hash

## use the image on this machine
- in configs/default.yaml replace the null on line 11 reading "arm64: null" with IMAGE_NAME
- copy the contents of the configs/machines/mac.yaml and paste it into configs/local.yaml
## check:
- uv run oa config

## play one live battle
- uv run oa smoke --tier 1
    - starts a server, plays one battle and removes the server. About a minute
    - should see tier 1 PASSED

## run the live tests
- run each of the 3 below in order, let each finish before the next
- uv run oa server up --set server.pool.base_port=8000
- uv run pytest tests/live --live -q
  - should see 10 passed
- uv run oa server down

## pool tests
- uv run oa smoke --tier 2
    - should see tier 2 PASSED


