"""From a Sokoban problem to PDDL, and from the plan of a planner back to actions."""

import re

from config import PDDL_DIR
from plans import LEFT, WAYS, initial_state

DOMAIN = {"a": PDDL_DIR / "domain_a.pddl", "b": PDDL_DIR / "domain_b.pddl"}
FULL = {"n": "north", "e": "east", "s": "south", "w": "west"}
SHORT = {v: k for k, v in FULL.items()}
UNIT_COSTS = {"drive": 1, "push": 1, "turn": 1}


def name(cell):
    return f"c{cell[0]}-{cell[1]}"


def write_problem(problem, model, state=None, costs=UNIT_COSTS, title="layout"):
    """The PDDL problem that starts from `state`, by default the initial state of the map."""
    robot, facing, boxes = state or initial_state(problem)
    rows, cols = problem.shape
    cells = [(r, c) for r in range(rows) for c in range(cols) if problem.free((r, c))]
    removes = set(problem.targets) if problem.sink else set()
    init = [f"(robot-at {name(robot)})"]
    if model == "b":
        init.append(f"(facing {FULL[facing]})")
        init += [f"(left {FULL[d]} {FULL[left]})" for d, left in LEFT.items()]
    for cell in cells:
        init.append(f"({'box-at' if cell in boxes else 'clear'} {name(cell)})")
        init.append(f"({'removes' if cell in removes else 'keeps'} {name(cell)})")
        for d, (dr, dc) in WAYS.items():
            other = (cell[0] + dr, cell[1] + dc)
            if problem.free(other):
                init.append(f"(next {name(cell)} {name(other)} {FULL[d]})")
    init.append("(= (total-cost) 0)")
    init += [f"(= ({k}-cost) {v})" for k, v in costs.items() if model == "b" or k != "turn"]
    # scenario 2: every cell is clear, that is no box is left. Otherwise: a box on every target
    goal = [f"(clear {name(c)})" for c in cells if c not in removes] if problem.sink else [
        f"(box-at {name(c)})" for c in problem.targets
    ]  # fmt: skip
    return "\n".join(
        [
            *(f"; {row}" for row in problem.grid),
            f"(define (problem {title})",
            f"  (:domain sokoban-{model})",
            "  (:objects",
            f"    {' '.join(map(name, cells))} - cell",
            f"    {' '.join(FULL.values())} - direction)",
            "  (:init",
            *(f"    {fact}" for fact in init),
            "  )",
            "  (:goal (and",
            *(f"    {fact}" for fact in goal),
            "  ))",
            "  (:metric minimize (total-cost)))",
            "",
        ]
    )


def read_plan(text, model):
    """Actions of the text format of plans/ from the lines written by a planner."""
    actions = []
    for line in re.findall(r"\(([^)]+)\)", text):
        words = line.split()
        if words[0].startswith("turn"):
            actions.append(words[0])
        else:
            actions.append("f" if model == "b" else SHORT[words[-1]])
    return actions
