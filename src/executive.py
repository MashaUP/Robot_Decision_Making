"""Plan, act, look, plan again: a planner on top of the learned policies.

python src/executive.py sokoban plans/sokoban_reference.txt           # a layout
python src/executive.py sokoban --size 10 --scenario 3 --boxes 2      # a random problem
python src/executive.py maze --rows 9 --cols 12 --seed 3              # a random maze
python src/executive.py maze --rows 9 --cols 12 --seed 3 --unknown    # seen one cell at a time

The plan is executed one action at a time. After each action the symbolic state is read again
from the simulator. If it is not the expected one, a new plan is made from the real state. The run
stops if no plan exists, or if the same action keeps failing in the same state.
"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from film import Film
from gen_maze import as_problem, gen_maze
from gen_sokoban import generate
from planner import solve
from plans import WAYS, initial_state, read_problem, solved, step
from search import search
from solve import Maze, Sokoban, load_policy


@dataclass
class Run:
    outcome: str = "running"  # solved, no plan, lost, stuck, too many actions
    first_plan: int = 0
    executed: int = 0
    replans: int = 0
    seconds: float = 0.0
    log: list = field(default_factory=list)


class SokobanMind:
    """Plans with Fast Downward, action model B: every action is one call to a policy."""

    def __init__(self, problem, configuration="satisficing"):
        self.problem, self.configuration = problem, configuration

    def look(self, state, plan):
        """The whole map is known: nothing new to see."""
        return False

    def plan(self, state):
        robot, _, boxes = state
        free = all(self.problem.free(c) for c in (robot, *boxes))
        if not free or len({robot, *boxes}) < 1 + len(boxes):
            return None  # not a state of the game any more
        for configuration in (self.configuration, "blind"):  # the second if the first gives up
            answer = solve(self.problem, "b", configuration, state, check=False)
            if answer.outcome in ("solved", "unsolvable"):
                break
        return answer.plan


class MazeMind:
    """Plans with A*. If the maze is unknown, a cell is free until a wall is seen there."""

    def __init__(self, problem, unknown=False):
        rows, cols = problem.shape
        self.problem, self.unknown = problem, unknown
        self.real = [[int(problem.grid[r][c] == "#") for c in range(cols)] for r in range(rows)]
        self.grid = [[0] * cols for _ in range(rows)] if unknown else self.real

    def look(self, state, plan):
        """Sees the walls around the robot. True if one of them is on the rest of the plan."""
        if not self.unknown:
            return False
        (r, c), _, _ = state
        for dr, dc in WAYS.values():
            if self.real[r + dr][c + dc]:
                self.grid[r + dr][c + dc] = 1
        cell = (r, c)
        for action in plan or ():
            cell = (cell[0] + WAYS[action][0], cell[1] + WAYS[action][1])
            if self.grid[cell[0]][cell[1]]:
                return True
        return False

    def plan(self, state):
        return search(self.grid, state[0], self.problem.goal, "astar").plan


class Token:
    """A robot without a body, whose actions always work: for questions about the plans alone."""

    class world:
        time = 0.0

    def __init__(self, problem):
        self.problem, self.now = problem, initial_state(problem)

    def state(self):
        return self.now

    def act(self, state, action):
        self.now = step(self.problem, state, action)


PATIENCE = 3  # times that the same action may fail in the same state


def supervise(robot, problem, mind, max_actions=200, replan=True, first=None, film=None, disturb=None):  # fmt: skip
    """Runs a robot of solve.py until the goal, or until it is clear that it cannot get there.

    `first` is the plan to start with, if there is one already. `disturb` is called after every
    action, to see what the executive does when something unexpected happens.
    """
    run, state, failed = Run(), robot.state(), Counter()
    mind.look(state, None)
    plan = list(first) if first else mind.plan(state)
    run.first_plan = len(plan or ())
    while True:
        if solved(problem, state):
            run.outcome = "solved"
        elif plan is None:
            run.outcome = "no plan"
        elif not plan:
            run.outcome = "lost"  # the plan is over and the goal is not reached
        elif failed and max(failed.values()) >= PATIENCE:
            run.outcome = "stuck"
        elif run.executed >= max_actions:
            run.outcome = "too many actions"
        if run.outcome != "running":
            run.seconds = robot.world.time
            return run
        action, *plan = plan
        expected, before = step(problem, state, action), robot.world.time
        if film:
            film.say(
                f"action {run.executed + 1}, plan {run.replans + 1}:  {robot.words(state, action)}"
            )
        robot.act(state, action)
        if disturb:
            disturb(robot)
        start, state = state, robot.state()
        good = state == expected
        failed[start, action] += not good
        run.executed += 1
        run.log.append({"action": action, "seconds": robot.world.time - before, "ok": good})
        blocked = mind.look(state, plan if good else None)
        if (not good or blocked) and not solved(problem, state):
            if not good and not replan:
                plan = []
                continue
            run.replans += 1
            plan = mind.plan(state)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("task", choices=["sokoban", "maze"])
    p.add_argument("layout", type=Path, nargs="?", help="a file of plans/, its plan is ignored")
    p.add_argument("--size", type=int, default=5)
    p.add_argument("--scenario", type=int, default=3)
    p.add_argument("--boxes", type=int, default=2)
    p.add_argument("--configuration", choices=["optimal", "satisficing"], default="satisficing")
    p.add_argument("--rows", type=int, default=9)
    p.add_argument("--cols", type=int, default=9)
    p.add_argument("--unknown", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", type=Path, default=None)
    a = p.parse_args()
    if a.layout:
        problem = read_problem(a.layout)
    elif a.task == "sokoban":
        problem = generate(a.size, a.scenario, a.boxes, a.seed)
    else:
        problem = as_problem(*gen_maze(a.rows, a.cols, a.seed))
    print("\n".join(problem.grid))
    rng, policy = np.random.default_rng(a.seed), load_policy(problem, seed=a.seed)
    film = Film(a.video, problem) if a.video else None
    if a.task == "sokoban":
        robot, mind = Sokoban(problem, policy, rng, film), SokobanMind(problem, a.configuration)
    else:
        robot, mind = Maze(problem, policy, rng, film), MazeMind(problem, a.unknown)
    run = supervise(robot, problem, mind, film=film)
    if film:
        film.close()
    print(f"{run.outcome}: first plan {run.first_plan} actions, executed {run.executed}, "
          f"{run.replans} new plans, {run.seconds:.0f} s")  # fmt: skip


if __name__ == "__main__":
    main()
