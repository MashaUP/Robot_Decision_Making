"""The executive at work: random problems, things that go wrong, unknown mazes.

python src/compare_execution.py sokoban     # random Sokoban, with and without new plans
python src/compare_execution.py costs       # costs of the actions from their measured duration
python src/compare_execution.py maze        # random mazes, also with an Ant that is moved by somebody
python src/compare_execution.py unknown     # distance walked when the maze is not known
"""

import argparse

import numpy as np

from common import save_json, write_csv
from config import OUT_DIR
from disturb import MovedAnt, MovedBox
from executive import MazeMind, SokobanMind, Token, supervise
from gen_maze import as_problem, gen_maze
from gen_sokoban import generate
from planner import solve
from plans import initial_state, step
from solve import Maze, Sokoban, load_policy

# cells per side, scenario, boxes
SOKOBAN = [(5, 1, 1), (5, 2, 2), (5, 3, 2), (10, 2, 2), (10, 3, 2), (10, 3, 3)]
MAZES = [(8, 8), (9, 12), (12, 16)]
LARGE_MAZES = [(25, 25), (50, 50), (100, 100)]

HEAVY = {"mass": (4.0, 9.0), "friction": (0.15, 0.3)}  # the data set stops at 2 kg


def show(row):
    print(
        " | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
        flush=True,
    )


def outcome(run, disturb=None):
    """What to write in a table about one run of the executive."""
    return {
        "outcome": run.outcome,
        "first_plan": run.first_plan,
        "executed": run.executed,
        "replans": run.replans,
        "seconds": run.seconds,
        "surprises": disturb.times if disturb else 0,
    }


def sokoban(n):
    """Boxes as in the data; boxes that are too heavy; boxes moved by somebody."""
    rows = []
    for size, scenario, boxes in SOKOBAN:
        for seed in range(n):
            problem = generate(size, scenario, boxes, seed)
            policy = load_policy(problem, seed=seed)
            for world, replan in (
                ("as in the data", True),
                ("heavy boxes", True),
                ("heavy boxes", False),
                ("moved boxes", True),
                ("moved boxes", False),
            ):
                rng = np.random.default_rng([size, scenario, boxes, seed])
                robot = Sokoban(problem, policy, rng, **(HEAVY if world == "heavy boxes" else {}))
                hand = MovedBox(rng) if world == "moved boxes" else None
                run = supervise(robot, problem, SokobanMind(problem), 400, replan, disturb=hand)
                row = {"size": size, "scenario": scenario, "boxes": boxes, "seed": seed}
                rows.append({**row, "world": world, "replan": replan, **outcome(run, hand)})
                show(rows[-1])
    write_csv(OUT_DIR / "execution_sokoban.csv", rows)


def kind_of(problem, state, action):
    """Which low-level policy an action of model B calls."""
    if action != "f":
        return "turn"
    return "push" if step(problem, state, action)[0] in state[2] else "drive"


def costs(n):
    """Mean duration of drive, push and turn, then optimal plans with these costs or with costs 1."""
    times = {"drive": [], "push": [], "turn": []}
    for seed in range(n):
        problem = generate(5, 3, 2, 100 + seed)  # not the problems of the comparison
        robot = Sokoban(problem, load_policy(problem, seed=seed), np.random.default_rng(seed))
        state = initial_state(problem)
        for a in supervise(robot, problem, SokobanMind(problem)).log:
            if not a["ok"]:
                break
            times[kind_of(problem, state, a["action"])].append(a["seconds"])
            state = step(problem, state, a["action"])
    # tenths of a second, because the planner wants whole numbers
    measured = {k: round(10 * float(np.mean(v))) for k, v in times.items()}
    samples = {k: len(v) for k, v in times.items()}
    spread = {k: float(10 * np.std(v)) for k, v in times.items()}
    save_json({"tenths": measured, "std": spread, "samples": samples}, OUT_DIR / "costs.json")
    print("costs in tenths of a second:", measured, samples)
    rows = []
    for size, scenario, boxes in SOKOBAN:
        for seed in range(n):
            problem = generate(size, scenario, boxes, seed)
            for name, c in (("one", {"drive": 1, "push": 1, "turn": 1}), ("measured", measured)):
                answer = solve(problem, "b", "blind", costs=c, check=False)
                if answer.plan is None:
                    continue
                state, count = initial_state(problem), {"drive": 0, "push": 0, "turn": 0}
                for action in answer.plan:
                    count[kind_of(problem, state, action)] += 1
                    state = step(problem, state, action)
                policy, rng = load_policy(problem, seed=seed), np.random.default_rng(seed)
                robot = Sokoban(problem, policy, rng)
                run = supervise(robot, problem, SokobanMind(problem), 400, first=answer.plan)
                row = {"size": size, "scenario": scenario, "boxes": boxes, "seed": seed}
                row |= {"costs": name, **count}
                row["expected_s"] = sum(count[k] * measured[k] for k in count) / 10
                rows.append({**row, **outcome(run)})
                show(rows[-1])
    write_csv(OUT_DIR / "execution_costs.csv", rows)


def maze(n):
    rows = []
    for size in MAZES:
        for seed in range(n):
            problem = as_problem(*gen_maze(*size, seed))
            for moved, replan in ((False, True), (True, True), (True, False)):
                rng = np.random.default_rng([*size, seed])
                robot = Maze(problem, load_policy(problem, seed=seed), rng)
                hand = MovedAnt(rng) if moved else None
                run = supervise(robot, problem, MazeMind(problem), 400, replan, disturb=hand)
                row = {"rows": size[0], "cols": size[1], "seed": seed, "moved": moved}
                rows.append({**row, "replan": replan, **outcome(run, hand)})
                show(rows[-1])
    write_csv(OUT_DIR / "execution_maze.csv", rows)


def unknown(n):
    """With the Ant in the simulator on the small mazes, with a robot without a body on all."""
    rows = []
    for size in MAZES + LARGE_MAZES:
        for seed in range(n):
            problem = as_problem(*gen_maze(*size, seed))
            shortest = len(MazeMind(problem).plan(initial_state(problem)))
            for simulated in (True, False) if size in MAZES else (False,):
                robot = Token(problem)
                if simulated:
                    rng = np.random.default_rng([*size, seed])
                    robot = Maze(problem, load_policy(problem, seed=seed), rng)
                run = supervise(robot, problem, MazeMind(problem, unknown=True), 50_000)
                row = {"rows": size[0], "cols": size[1], "seed": seed, "simulated": simulated}
                row |= {"shortest": shortest, "ratio": run.executed / shortest}
                rows.append({**row, **outcome(run)})
                show(rows[-1])
    write_csv(OUT_DIR / "execution_unknown.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["sokoban", "costs", "maze", "unknown"])
    p.add_argument("--n", type=int, default=20, help="random problems of each size")
    a = p.parse_args()
    globals()[a.what](a.n)


if __name__ == "__main__":
    main()
