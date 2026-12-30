"""The AI part: PDDL, planner, generators, search algorithms, executive."""

import numpy as np
import pytest

import plans
from compare_planners import with_turns
from config import PLANS_DIR
from executive import MazeMind, SokobanMind, Token, supervise
from gen_maze import as_problem, gen_maze
from gen_sokoban import generate, write_layout
from planner import CONFIGURATIONS, solve
from search import distances, manhattan, search


# The assignment gives the optimal costs of its example: 11 with model A, 20 with model B
@pytest.mark.parametrize("model, best", [("a", 11), ("b", 20)])
def test_optimal_cost_of_the_reference(model, best):
    problem = plans.read_problem(PLANS_DIR / "sokoban_reference.txt")
    answer = solve(problem, model, "optimal")
    assert (answer.outcome, answer.cost, answer.valid) == ("solved", best, True)
    problem.plan = answer.plan
    assert plans.solved(problem, plans.expected_states(problem)[-1])


@pytest.mark.parametrize("scenario, boxes", [(1, 1), (2, 2), (3, 2)])
def test_generated_problems_have_a_solution(scenario, boxes, tmp_path):
    for seed in range(3):
        problem = generate(5, scenario, boxes, seed)
        assert len(problem.boxes) == boxes
        assert len(problem.targets) == (boxes if scenario == 3 else 1)
        assert problem.sink == (scenario == 2)
        assert problem.grid == generate(5, scenario, boxes, seed).grid  # the seed decides all
        path = tmp_path / "layout.txt"
        path.write_text(write_layout(problem), encoding="utf-8")
        assert plans.read_problem(path).grid == problem.grid
        for model in "ab":
            cost = {}
            for configuration in CONFIGURATIONS:
                answer = solve(problem, model, configuration)
                assert answer.valid  # says Unified Planning
                problem.plan = answer.plan  # and now our own rules
                assert plans.solved(problem, plans.expected_states(problem)[-1])
                cost[configuration] = answer.cost
            assert cost["optimal"] == cost["blind"] <= cost["satisficing"]


@pytest.mark.parametrize("grid", [["B..", ".S.", "..T"], [".B..", ".S..", "..T.", "...."]])
def test_lost_boxes_have_no_plan(grid):
    """A box in a corner, and one against a wall that has no target along it."""
    problem = plans.Problem(grid, [])
    for configuration in CONFIGURATIONS:
        answer = solve(problem, "b", configuration)
        assert (answer.outcome, answer.plan) == ("unsolvable", None)


def test_turns_added_to_a_plan_of_model_a():
    assert with_turns(["n", "n", "e", "w"], "n") == [
        *["f", "f", "turn_right_90", "f", "turn_left_90", "turn_left_90", "f"]
    ]


@pytest.mark.parametrize("size", [(8, 8), (9, 12), (12, 16), (31, 31)])
def test_mazes(size):
    for seed in range(5):
        grid, start, goal = gen_maze(*size, seed)
        assert np.array_equal(grid, gen_maze(*size, seed)[0])
        assert grid[0].all() and grid[-1].all() and grid[:, 0].all() and grid[:, -1].all()
        free = {(int(r), int(c)) for r, c in np.argwhere(grid == 0)}
        assert set(distances(grid, start)) == free and goal in free
        # a connected graph without loops has one edge less than its nodes
        edges = sum(((r, c + 1) in free) + ((r + 1, c) in free) for r, c in free)
        assert edges >= len(free)


def test_search_algorithms():
    for seed in range(10):
        grid, start, goal = gen_maze(21, 21, seed)
        far = distances(grid, goal)
        found = {a: search(grid.tolist(), start, goal, a) for a in ("astar", "uniform", "greedy")}
        assert found["astar"].cost == found["uniform"].cost == far[start]
        assert found["greedy"].cost >= far[start]
        assert found["astar"].expanded <= found["uniform"].expanded
        for cell, d in far.items():
            assert manhattan(cell, goal) <= d  # admissible
            for dr, dc in plans.WAYS.values():  # consistent
                after = (cell[0] + dr, cell[1] + dc)
                if after in far:
                    assert manhattan(cell, goal) <= 1 + manhattan(after, goal)


def test_no_way_out():
    assert search([[0, 1, 0]], (0, 0), (0, 2)).plan is None


class Clumsy(Token):
    """One action out of five does nothing."""

    def __init__(self, problem):
        super().__init__(problem)
        self.rng = np.random.default_rng(0)

    def act(self, state, action):
        if self.rng.random() > 0.2:
            super().act(state, action)


def test_the_executive_plans_again():
    problem = generate(5, 3, 2, 1)
    run = supervise(Token(problem), problem, SokobanMind(problem))
    assert (run.outcome, run.replans, run.executed) == ("solved", 0, run.first_plan)
    run = supervise(Clumsy(problem), problem, SokobanMind(problem))
    assert run.outcome == "solved" and run.replans > 0 and run.executed > run.first_plan
    run = supervise(Clumsy(problem), problem, SokobanMind(problem), replan=False)
    assert run.outcome == "lost"


def test_the_executive_stops_when_there_is_no_plan():
    problem = plans.Problem(["B..", ".S.", "..T"], [])
    assert supervise(Token(problem), problem, SokobanMind(problem)).outcome == "no plan"


def test_unknown_maze():
    for seed in range(5):
        problem = as_problem(*gen_maze(12, 16, seed))
        shortest = len(MazeMind(problem).plan(plans.initial_state(problem)))
        run = supervise(Token(problem), problem, MazeMind(problem, unknown=True), 1000)
        assert run.outcome == "solved" and run.executed >= shortest
