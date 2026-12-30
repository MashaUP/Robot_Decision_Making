"""Run a plan in the simulator, one action at a time, with the learned policies.

python src/solve.py plans/sokoban_reference.txt                   # one run, action by action
python src/solve.py plans/maze_reference.txt --runs 100           # success rate
python src/solve.py plans/maze_reference.txt --video maze.mp4
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from common import save_json
from config import CELL, FRICTION_RANGE, MASS_RANGE, MODELS_DIR, OUT_DIR, TIME_LIMIT
from controllers import Drive, Push, Turn, Walk, World, run
from evaluate import wilson
from models import MLP
from plans import WAYS, YAW, expected_states, initial_state, read_problem, solved, step
from scenes import box, build, tile, wall
from sim import wrap

WALL = {"push": ("0.30 0.36 0.42 1", 0.35), "walk": ("0.7 0.35 0 1", 0.25)}  # colour, height


def walls(problem, task):
    """One block for each wall of the map, and a thin border if the map has none."""
    colour, height = WALL[task]
    bodies = [
        wall(f"wall_{r}_{c}", *problem.centre((r, c)), CELL, CELL, height, colour)
        for r, c in problem.walls
    ]
    rows, cols = problem.shape
    edge = [
        (r, c) for r in range(rows) for c in range(cols) if r in (0, rows - 1) or c in (0, cols - 1)
    ]
    if not any(problem.free(cell) for cell in edge):
        return bodies
    north_west, south_east = problem.centre((-0.5, -0.5)), problem.centre((rows - 0.5, cols - 0.5))
    middle, size = (north_west + south_east) / 2, north_west - south_east
    d = 0.05  # half the thickness of the border
    for name, x, y, length, width in [
        ("north", north_west[0] + d, middle[1], 2 * d, size[1] + 4 * d),
        ("south", south_east[0] - d, middle[1], 2 * d, size[1] + 4 * d),
        ("west", middle[0], north_west[1] + d, size[0], 2 * d),
        ("east", middle[0], south_east[1] - d, size[0], 2 * d),
    ]:
        bodies.append(wall(f"border_{name}", x, y, length, width, height, colour))
    return bodies


class Sokoban:
    """The wheeled robot, with boxes that weigh and rub differently in every run."""

    task, limit = "push", TIME_LIMIT

    def __init__(self, problem, policy, rng, film=None, mass=MASS_RANGE, friction=FRICTION_RANGE):
        self.problem, self.policy = problem, policy
        self.boxes = [f"box{i + 1}" for i in range(len(problem.boxes))]
        self.mass = dict(zip(self.boxes, rng.uniform(*mass, len(self.boxes))))
        self.friction = dict(zip(self.boxes, rng.uniform(*friction, len(self.boxes))))
        bodies = walls(problem, "push")
        for i, cell in enumerate(problem.targets):
            colour = {"rgba": "0.12 0.13 0.16 1"} if problem.sink else {}  # a hole
            bodies.append(tile(f"target{i + 1}", *problem.centre(cell), 0.9 * CELL, **colour))
        for name, cell in zip(self.boxes, problem.boxes):
            xy = problem.centre(cell) + rng.uniform(-0.03, 0.03, 2)
            yaw = rng.uniform(-0.05, 0.05)
            bodies.append(box(name, *xy, self.mass[name], self.friction[name], yaw))
        model = build("diffdrive", bodies, self.boxes)
        yaw = YAW[problem.facing] + rng.uniform(-0.1, 0.1)
        self.world = World(model, "diffdrive", yaw, film)

    def state(self):
        """The symbolic state read from the simulator."""
        turns = {way: abs(wrap(yaw - self.world.yaw())) for way, yaw in YAW.items()}
        boxes = (self.problem.cell_of(self.world.xy(b)) for b in self.boxes)
        cell = self.problem.cell_of(self.world.xy())
        return cell, min(turns, key=turns.get), tuple(sorted(boxes))

    def words(self, state, action):
        """What the action means here, for the video."""
        if action != "f":
            return action
        ahead = step(self.problem, state, action)[0]
        if ahead not in state[2]:
            return "f: drive one cell"
        name = self.box_in(ahead)
        return f"f: push a box of {self.mass[name]:.1f} kg, friction {self.friction[name]:.2f}"

    def box_in(self, cell):
        return next(b for b in self.boxes if self.problem.cell_of(self.world.xy(b)) == cell)

    def act(self, state, action):
        robot, facing, boxes = state
        after = step(self.problem, state, action)
        yaw, centre = YAW[after[1]], self.problem.centre
        if action != "f":
            return run(self.world, Turn(yaw), self.limit)
        if after[0] not in boxes:
            return run(self.world, Drive(centre(after[0]), yaw), self.limit)
        dr, dc = WAYS[facing]
        beyond = (after[0][0] + dr, after[0][1] + dc)
        name = self.box_in(after[0])
        ok = run(self.world, Push(self.policy, name, centre(beyond)), self.limit)
        # the robot is now against the box: it goes back to the centre of the cell left by the
        # box, or to the cell it came from if the box is still in the way
        moved = self.problem.cell_of(self.world.xy(name)) == beyond
        if moved and self.problem.sink and beyond in self.problem.targets:
            self.remove(name)
        return run(self.world, Drive(centre(after[0] if moved else robot), yaw), self.limit) and ok

    def remove(self, name):
        """The box is gone: out of the scene, where nothing can touch it."""
        at = self.world.model.joint(f"{name}_freejoint").qposadr[0]
        self.world.data.qpos[at : at + 2] = 40, 40 + len(self.boxes)
        self.world.refresh()
        self.boxes.remove(name)


class Maze:
    """The Ant, from the start cell to the goal."""

    task, limit = "walk", TIME_LIMIT

    def __init__(self, problem, policy, rng, film=None):
        self.problem, self.policy = problem, policy
        bodies = walls(problem, "walk")
        bodies.append(tile("exit", *problem.centre(problem.goal), 0.9 * CELL))
        model = build("ant", bodies)
        self.world = World(model, "ant", rng.uniform(-np.pi, np.pi), film)

    def state(self):
        return self.problem.cell_of(self.world.xy()), self.problem.facing, ()

    def words(self, state, action):
        return {"n": "north", "s": "south", "e": "east", "w": "west"}[action]

    def act(self, state, action):
        cell = step(self.problem, state, action)[0]
        return run(self.world, Walk(self.policy, self.problem.centre(cell)), self.limit)


def execute(problem, policy, rng, film=None, verbose=False):
    """Follow the plan of a problem. It stops at the first action that does not do its job."""
    kind = Maze if problem.goal is not None else Sokoban
    robot = kind(problem, policy, rng, film)
    expected, log = expected_states(problem), []
    for i, action in enumerate(problem.plan):
        if film:
            film.say(f"{i + 1}/{len(problem.plan)}  {robot.words(expected[i], action)}")
        before = robot.world.time
        in_time = robot.act(expected[i], action)
        good = robot.state() == expected[i + 1]
        log.append({"action": action, "seconds": robot.world.time - before, "ok": good})
        if verbose:
            note = "" if good else "  <- not where it should be"
            note += "" if in_time else "  (out of time)"
            print(f"{i + 1:3d}  {action:14s} {log[-1]['seconds']:5.2f} s{note}")
        if not good:
            break
    return {
        "solved": len(log) == len(problem.plan) and solved(problem, robot.state()),
        "actions": sum(a["ok"] for a in log),
        "seconds": robot.world.time,
        "log": log,
    }


def load_policy(problem, path=None, seed=0):
    torch.set_num_threads(1)  # one state at a time: more threads would only wait for each other
    task = "walk" if problem.goal is not None else "push"
    return MLP.load(path or MODELS_DIR / f"{task}.pt", seed=seed).act


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("plan", type=Path)
    p.add_argument("--model", type=Path, default=None, help="default: models/push.pt or walk.pt")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", type=Path, default=None, help="film the first run")
    a = p.parse_args()
    problem = read_problem(a.plan)
    policy = load_policy(problem, a.model, a.seed)
    start = initial_state(problem)
    print(f"{a.plan.name}: {len(problem.plan)} actions from {start[0]}")
    film = None
    if a.video:
        from film import Film

        film = Film(a.video, problem)
    runs = []
    for i in range(a.runs):
        rng = np.random.default_rng([a.seed, i])
        runs.append(execute(problem, policy, rng, film if i == 0 else None, a.runs == 1))
        if film and i == 0:
            film.close()
            print("saved", a.video)
    good = [r for r in runs if r["solved"]]
    low, high = wilson(len(good), len(runs))
    result = {
        "plan": a.plan.stem,
        "plan_length": len(problem.plan),
        "model": a.model.stem if a.model else ("push" if problem.goal is None else "walk"),
        "runs": len(runs),
        "solved": len(good) / len(runs),
        "ci": [low, high],
        "seconds": float(np.mean([r["seconds"] for r in good])) if good else None,
        "actions_ok": sum(r["actions"] for r in runs),
        "actions_tried": sum(len(r["log"]) for r in runs),
    }
    print(
        f"solved {len(good)}/{len(runs)}"
        + (f", {result['seconds']:.0f} s on average" if good else "")
    )
    if a.runs > 1:
        save_json(result, OUT_DIR / f"solve_{a.plan.stem}_{result['model']}.json")


if __name__ == "__main__":
    main()
