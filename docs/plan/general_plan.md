# General Plan

## Agent Structure
- Split into 3 agents to allow finer tuning of each behavior
- Split attempts to avoid discussed issue of balancing farming vs winning immediately
- Build+Train in order 1->2->3

1) Squad Agent - Controls actions of a single group of units (a squad of units)
    - Controls micro decisions on a single unit level
        - ex: unit positioning, which units attack, who they attack
    - Trained on small scale battles
        - ex: 3v3-5v5 battles, similar to sc2 implementation
2) Economy Agent - Controls how money is spent
    - Chooses where to place buildings
    - Controls queue of what building and units are being produced
    - Maybe small NN component would work better then VLA
3) Captain Agent - Controls strategy of entire battle
    - Directs squads of units as a whole
        - gives an entire squad a single order
            - ex: go fight that group of enemies
        - allows for learning macro combat strategies such as flanking or a combined assault
    - Requests what units are produced
        - sends request to Economy Agent

## Training Structure
1) Heuristic Agent
   - Heuristic built and manually tweaked until X% of episodes are won
   - Training data created by storing episode data
   - Specifics of heuristic agent implementation control VLA personality
     - ex: heuristic that plays very aggressively will teach VLA to do the same
2) VLA Agent
    - Trained on actions taken by Heuristic Agent
    - Likely will need to implement further training methods for results >= heuristic agent
      - Specifics can be decided once heuristic + VLA training is set up

