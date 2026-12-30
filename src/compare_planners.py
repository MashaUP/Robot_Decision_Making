"""Fast Downward on random Sokoban problems: two action models, three configurations.

python src/compare_planners.py                    # -> results/planners.csv, about an hour
python src/compare_planners.py --seeds 2 --seconds 10
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

from common import write_csv
from config import OUT_DIR
from gen_sokoban import generate
from planner import CONFIGURATIONS, solve
from plans import LEFT, RIGHT, expected_states, solved

# (cells per side, scenario, boxes)
CASES = [
    *[(5, 1, 1), (5, 2, 2), (5, 3, 2), (5, 3, 3)],
    *[(10, 1, 1), (10, 2, 2), (10, 2, 3), (10, 3, 2), (10, 3, 3), (10, 3, 4)],
    *[(15, 1, 1), (15, 2, 2), (15, 3, 2), (15, 3, 3)],
]

# With these costs model B looks for the fewest moves and, among them, for the fewest turns. This
# is the best that an optimal plan of model A can do once the turns are added.
MOVES_FIRST = {"drive": 1000, "push": 1000, "turn": 1}


def with_turns(plan, facing):
    """A plan of model A for the robot that turns: before a move it turns the shortest way."""
    actions = []
    for way in plan:
        if way == LEFT[facing]:
            actions.append("turn_left_90")
        elif way == RIGHT[facing]:
            actions.append("turn_right_90")
        elif way != facing:
            actions += ["turn_left_90", "turn_left_90"]
        actions.append("f")
        facing = way
    return actions


def one(case):
    """All the planners on one problem."""
    size, scenario, boxes, seed, seconds, memory = case
    problem, rows = generate(size, scenario, boxes, seed), []
    limits = {"seconds": seconds, "memory": memory}
    runs = [(model, name, {}) for model in "ab" for name in CONFIGURATIONS]
    runs.append(("b", "moves first", {"configuration": "blind", "costs": MOVES_FIRST}))
    for model, name, options in runs:
        a = solve(problem, model, **{"configuration": name, **options, **limits})
        row = {"size": size, "scenario": scenario, "boxes": boxes, "seed": seed}
        row |= {"model": model, "configuration": name, "outcome": a.outcome}
        row |= {"cost": len(a.plan) if a.plan is not None else None, "expanded": a.expanded}
        row |= {"seconds": a.seconds, "memory_mb": a.memory_mb, "valid": a.valid}
        if a.plan is not None:
            problem.plan = a.plan
            if not (a.valid and solved(problem, expected_states(problem)[-1])):
                raise RuntimeError(f"wrong plan for {row}")
            if model == "a":
                row["cost_with_turns"] = len(with_turns(a.plan, problem.facing))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seconds", type=int, default=30, help="time limit of each run")
    p.add_argument("--memory", default="2G")
    p.add_argument("--jobs", type=int, default=2, help="planners that run at the same time")
    a = p.parse_args()
    cases = [(*c, s, a.seconds, a.memory) for c in CASES for s in range(a.seeds)]
    rows = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for case, found in zip(cases, pool.map(one, cases)):
            rows += found
            words = ", ".join(
                f"{r['model']} {r['configuration'][:5]} {r['cost'] or r['outcome']}" for r in found
            )
            print(
                f"{case[0]}x{case[0]} scenario {case[1]}, {case[2]} boxes, seed {case[3]}: {words}",
                flush=True,
            )
            write_csv(OUT_DIR / "planners.csv", rows)


if __name__ == "__main__":
    main()
