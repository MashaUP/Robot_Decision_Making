# One cell at a time

**Two robots learn a single step from recorded examples: one pushes a box to the next cell, the other walks there on four legs. A planner puts the steps together, solves any Sokoban or maze it is given, and thinks again when something goes wrong.**

[![tests](https://github.com/MashaUP/Robot_Decision_Making/actions/workflows/tests.yml/badge.svg)](https://github.com/MashaUP/Robot_Decision_Making/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4-1f6feb)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

![The wheeled robot solves a Sokoban and the Ant explores a maze](docs/both-tasks.webp)

*Left: a Sokoban. Right: a maze that the Ant does not know, where a wall gets its colour when the Ant sees it. Every push and every step comes from a neural network that has learned from examples. The clock is the simulated time.*

## How it works

1. **Examples.** An expert was recorded while it pushed 1000 boxes and while it walked to 1000 targets: what the robot saw, what the expert did, 25 times a second.
2. **A regression.** A small neural network learns to answer as the expert: from distances and angles to the speed of two wheels, from the posture of the Ant to the torque of eight joints.
3. **A distribution, not a number.** The network gives the mean of the action. The Ant draws its actions around that mean: without this noise it stops for ever after a cell or two.
4. **A plan.** Sokoban becomes a planning problem in PDDL, solved by [Fast Downward](https://www.fast-downward.org); the maze is searched with A\*. A plan can also be a text file written by hand.
5. **A look after every action.** The program reads from the simulator where robot and boxes are. If they are not where the plan expects them, it makes a new plan from there.

## Try it now

The trained policies are in `models/`, so no data set is needed and nothing has to be trained. Python 3.12 or 3.13, no GPU.

```bash
git clone https://github.com/MashaUP/Robot_Decision_Making.git
cd Robot_Decision_Making
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/solve.py plans/sokoban_reference.txt              # a few seconds, action by action
python src/solve.py plans/maze_reference.txt --runs 20       # how often it works
python src/solve.py plans/maze_large.txt --video maze.mp4    # a film of it (minutes, if there is no graphics card)
```

These follow the plans written by hand in [`plans/`](plans). Now without a plan, on problems made on the spot:

```bash
python src/executive.py sokoban --size 10 --scenario 3 --boxes 3 --seed 4
python src/executive.py sokoban plans/sokoban_reference.txt --configuration optimal
python src/executive.py maze --rows 12 --cols 16 --seed 2
python src/executive.py maze --rows 9 --cols 12 --unknown --video unknown.mp4
```

With `--unknown` the Ant sees only the walls around its own cell, and finds the way while it walks. The scenarios of Sokoban are 1 (one box), 2 (one hole that swallows all the boxes) and 3 (as many targets as boxes).

## Results of the policies

| | How often it works | On average |
|:--|--:|:--|
| Push a box of 0.5 to 2 kg to the next cell | 99.9% of 1000 | 0.7 cm from the target, 4.1 s |
| Walk to a point 0.5 to 1 m away | 99.9% of 1000 | 2.1 cm from it, 3.6 s |
| Ten walks in a row | 99.3% of 300 | |
| Sokoban of the assignment, 20 actions | 100 of 100 | 69 s |
| Sokoban with a corridor, 20 actions | 100 of 100 | 67 s |
| 9x9 maze of the assignment, 12 moves | 100 of 100 | 52 s |
| 9x12 maze, 15 moves | 100 of 100 | 66 s |

Boxes, starts and headings change every time. The first three rows are the mean of three trainings, on starts that were not used to choose anything.

Videos: [six pushes](videos/push_examples.mp4), [four walks](videos/walk_examples.mp4), [mean action against drawn actions](videos/walk_mean_or_sample.mp4), [Sokoban of the assignment](videos/sokoban_reference.mp4), [Sokoban with a corridor](videos/sokoban_corridor.mp4), [9x9 maze](videos/maze_reference.mp4), [9x12 maze](videos/maze_large.mp4).

## Results of the planners

| Random problems | Solved | |
|:--|--:|:--|
| Sokoban, plan only: up to 15x15 cells, up to 4 boxes, 30 s at most | 129 of 140 | with the best possible plan; 139 with any plan |
| Sokoban, executed by the robot | 120 of 120 | 5,119 actions, none went wrong |
| Sokoban, while somebody moves the boxes | 112 of 120 | 30 if the robot does not think again |
| Mazes up to 12x16, walked by the Ant | 60 of 60 | |
| Mazes, while somebody moves the Ant | 60 of 60 | 18 if it does not think again |
| Mazes that the Ant does not know | 60 of 60 | 1.2 times the shortest path on average |

Five of the 8 Sokoban that are missing had become impossible, and the planner proves it.

Videos: [10x10 Sokoban with three boxes](videos/ai_sokoban_10x10.mp4), [a hole that swallows the boxes](videos/ai_sokoban_holes.mp4), [somebody moves the boxes](videos/ai_sokoban_moved_boxes.mp4), [somebody moves the Ant](videos/ai_maze_moved_ant.mp4), [an unknown maze](videos/ai_maze_unknown.mp4).

## Four surprises

**The weight of the box hardly matters.** A policy that is not told mass and friction succeeds in 99.3% of the pushes, one that is told them in 99.9%. At every step it sees where the box is, and that is enough. On ice it is not: there the first one succeeds in 2% of the cases, the second in 42%.

**A symmetry that should help makes everything worse.** The Ant is the same after a quarter turn and in a mirror, so every recorded step is worth eight. With the copies the success falls from 96% to 38%. The robot is symmetric, but the expert is not: it walks with the target on its right, and the network learns the average of eight experts that do different things.

**Without noise the Ant does not leave.** With the mean of the policy it completes ten walks in a row in 0.3% of the runs, with draws from the same policy in 99.7%. At the end of a walk it is crouched, in a posture where no recorded walk begins, and the mean action keeps it there. A small random push is enough to set off. [Watch the two side by side](videos/walk_mean_or_sample.mp4).

![Runs of ten cells completed and time of a walk, against the noise of the policy](results/figures/noise.png)

**The best heuristic is not the fastest.** To find an optimal plan, A\* with the LM-cut heuristic looks at 12 times fewer states than A\* without any. But each state takes a hundred times longer, and on the harder problems the search without a heuristic answers five times sooner.

![Expanded states and time of the three planners, as the problems grow](results/figures/ai_planners.png)

## Train it again

Put the two data sets of the course in `data/` ([how](data/README.md)), then:

```bash
python src/check_setup.py          # libraries, drawing, data within reach
python src/check_data.py           # the simulator goes through the recorded states

python src/train.py                # the final policies, three seeds each: 11 minutes
python src/finetune_rl.py          # optional: the Ant goes on learning in the simulator, 8 minutes

python src/experiments.py search   # one of: families, search, amount, kind, params, noise, frame
python src/make_plots.py           # figures from the tables in results/
python src/make_videos.py
```

Times are for two CPU cores. No GPU is needed. The experiments on planning need no data set:

```bash
python src/compare_planners.py               # 140 random Sokoban, 3 planners: about an hour
python src/compare_search.py                 # A*, uniform cost and greedy, up to 200x200 blocks
python src/compare_execution.py sokoban      # one of: sokoban, costs, maze, unknown
python src/make_plots_ai.py
```

## Limits

- The policies are reliable where the data are: boxes of 0.5 to 2 kg, friction from 0.1 to 0.3, targets within one cell. [What happens outside](results/figures/params.png): 4 kg still works, ice does not.
- New plans repair surprises, not inability: if a box is too heavy to be pushed, the robot tries three times and gives up.
- Optimal plans are found within seconds up to 3 or 4 boxes on a 10x10 grid. Beyond, only the satisficing planner answers.
- The Ant that learned with reinforcement (`models/walk_rl.pt`) is twice as fast, but it fails in 1 to 4 mazes out of 100, mostly because it falls on its back. The cloned one is the default.
- Developed and tested on Linux. Nothing in the code depends on it, but Windows and macOS were not tried; there Fast Downward has no limit on its memory.

## Find your way around

| Folder | |
|:--|:--|
| `plans/` | Four problems with a plan written by hand |
| `pddl/` | The two domains of Sokoban, and some problems |
| `models/` | The trained policies |
| `videos/`, `results/` | Films, tables and figures: everything behind the numbers of this page |
| `assets/` | The two robots for MuJoCo |
| `data/` | Where the data sets go |
| `src/` | The scripts |

| File in `src/` | What it does |
|:--|:--|
| `config.py` | Paths, names of the inputs, sizes of the world |
| `scenes.py`, `sim.py` | Builds the simulated scenes; runs hundreds of them in parallel |
| `push_env.py`, `walk_env.py` | The two tasks: what the robot sees, when an action is over |
| `datasets.py`, `check_data.py` | Loads and splits the data; compares them with the simulator |
| `symmetry.py` | Mirrored and turned robots |
| `models.py` | Linear, polynomial, nearest neighbours, neural network |
| `evaluate.py`, `experiments.py` | Success rates; all the comparisons |
| `train.py`, `finetune_rl.py` | Final policies; reinforcement learning (PPO) |
| `plans.py`, `controllers.py`, `solve.py` | Reads a plan, drives and turns, runs the plan in the simulator |
| `gen_sokoban.py`, `pddl.py`, `planner.py` | Random Sokoban with a solution; PDDL; Fast Downward and the validation of its plans |
| `gen_maze.py`, `search.py` | Random mazes; A\*, uniform cost and greedy search |
| `executive.py`, `disturb.py` | Plans, acts, looks, plans again; things that go wrong on purpose |
| `compare_planners.py`, `compare_search.py`, `compare_execution.py` | The experiments on planning |
| `make_plots.py`, `make_plots_ai.py`, `make_videos.py`, `film.py` | Figures and videos |

## Tests

```bash
pip install pytest
python -m pytest                   # 47 tests, less than a minute
```

They compare the simulated states with those of the course notebooks, check the symmetries against the physics, the split of the data, the length of the plans given by the assignment, the plans of all the planners with two validators, the heuristic of A\* on every cell of random mazes, and solve a Sokoban and a maze with the policies of the repository.

## Credits

Homework for the courses of Machine Learning and Artificial Intelligence, Sapienza University of Rome, 2026/27. By [Andrea Masciarelli](https://github.com/MashaUP), code under the [MIT license](LICENSE). The models of the two robots and the data sets are by the teachers of the two courses (S. Bernardini, L. Iocchi, F. Maiorana, D. Gigliotti); the large maze is from [OGBench](https://github.com/seohongpark/ogbench). Plans by [Fast Downward](https://www.fast-downward.org), checked with [Unified Planning](https://github.com/aiplan4eu/unified-planning). Code and texts were written with the help of generative AI (Claude, by Anthropic).
