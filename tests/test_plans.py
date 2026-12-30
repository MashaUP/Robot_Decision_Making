"""Text plans, controllers, and the whole task with the policies of the repository."""

from collections import deque

import numpy as np
import pytest

import plans
from config import MODELS_DIR, PLANS_DIR
from controllers import Drive, Turn, World, run
from scenes import build
from sim import wrap
from solve import Maze, Sokoban, execute, load_policy


def shortest(problem):
    """Length of the shortest plan, by breadth-first search."""
    actions = plans.PUSH_ACTIONS if problem.goal is None else plans.WALK_ACTIONS
    start = plans.initial_state(problem)
    queue, seen = deque([(start, 0)]), {start}
    while queue:
        state, n = queue.popleft()
        if plans.solved(problem, state):
            return n
        for a in actions:
            try:
                after = plans.step(problem, state, a)
            except ValueError:
                continue
            if after not in seen:
                seen.add(after)
                queue.append((after, n + 1))


# The assignment gives the length of the shortest plan of its two examples: 20 and 12
@pytest.mark.parametrize(
    "name, best",
    [
        ("sokoban_reference", 20),
        ("sokoban_corridor", 20),
        ("maze_reference", 12),
        ("maze_large", 15),
    ],
)
def test_plans_are_correct_and_short(name, best):
    problem = plans.read_problem(PLANS_DIR / f"{name}.txt")
    assert plans.solved(problem, plans.expected_states(problem)[-1])
    assert len(problem.plan) == best == shortest(problem)


def test_illegal_plans_are_refused():
    grid = ["S.#", ".B#", ".BT"]
    for plan, facing, words in (
        (["f"], "n", "hit a wall"),
        (["e", "s"], "n", "cannot move"),
        (["jump"], "n", "unknown action"),
    ):
        with pytest.raises(ValueError, match=words):
            plans.expected_states(plans.Problem(grid, plan, facing))


def test_cells_and_metres():
    p = plans.Problem(["...", ".S.", "..G"], [])
    assert np.allclose(p.centre((0, 1)), [1, 0])  # north is x
    assert np.allclose(p.centre((1, 0)), [0, 1])  # west is y
    assert all(p.cell_of(p.centre((r, c))) == (r, c) for r in range(3) for c in range(3))


def test_drive_and_turn():
    world = World(build("diffdrive"), "diffdrive", yaw=0.08)
    assert run(world, Drive((1.0, 0.0), 0.0), 10)
    assert np.linalg.norm(world.xy() - [1, 0]) < 0.03
    assert run(world, Turn(np.pi / 2), 10)
    assert abs(wrap(world.yaw() - np.pi / 2)) < 0.02
    assert run(world, Drive((1.0, -0.5), np.pi / 2), 10)  # backwards
    assert np.linalg.norm(world.xy() - [1, -0.5]) < 0.03


def test_symbolic_state_of_the_scene():
    problem = plans.read_problem(PLANS_DIR / "sokoban_reference.txt")
    scene = Sokoban(problem, None, np.random.default_rng(0))
    assert scene.state() == plans.initial_state(problem)
    maze = plans.read_problem(PLANS_DIR / "maze_large.txt")
    assert Maze(maze, None, np.random.default_rng(0)).state()[0] == maze.start


@pytest.mark.skipif(not (MODELS_DIR / "push.pt").exists(), reason="no trained policies")
@pytest.mark.parametrize("name", ["sokoban_corridor", "maze_reference"])
def test_learned_policies_solve_the_task(name):
    problem = plans.read_problem(PLANS_DIR / f"{name}.txt")
    result = execute(problem, load_policy(problem), np.random.default_rng(1))
    assert result["solved"], result["log"][-1]
