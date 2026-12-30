"""Fast Downward on a PDDL problem, with limits, and an independent check of its plans.

Three configurations:
    optimal      A* with the LM-cut heuristic: the first plan found has the lowest cost
    blind        A* without a heuristic: the same guarantee, more states, each one much faster
    satisficing  LAMA-first: greedy best-first search with landmarks and FF, any plan is good
"""

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from pddl import DOMAIN, UNIT_COSTS, read_plan, write_problem

CONFIGURATIONS = {
    "optimal": ["--search", "astar(lmcut(), max_time={seconds})"],
    "blind": ["--search", "astar(blind(), max_time={seconds})"],
    "satisficing": ["--alias", "lama-first"],
}
# https://www.fast-downward.org/ExitCodes
OUTCOMES = {
    0: "solved",
    10: "unsolvable",
    11: "unsolvable",
    12: "time",
    20: "memory",
    22: "memory",
    21: "time",
    23: "time",
    24: "memory",
}

# Fast Downward can limit the time and the memory of the whole run only on Linux, where the
# experiments of the report were made. Elsewhere there is only the limit on the time of A*.
CAN_LIMIT = sys.platform == "linux"


@dataclass
class Answer:
    outcome: str  # solved, unsolvable, time, memory...
    plan: list | None = None  # actions in the format of plans/
    cost: int | None = None
    expanded: int | None = None
    seconds: float | None = None  # translation and search
    memory_mb: float | None = None
    valid: bool | None = None  # what the validator says


def _number(pattern, text):
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def validate(domain, problem, plan):
    """Runs the plan with the validator of Unified Planning, which shares no code with the planner."""
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import PlanValidator, get_environment

    get_environment().credits_stream = None
    reader = PDDLReader()
    task = reader.parse_problem(str(domain), str(problem))
    steps = reader.parse_plan(task, str(plan))
    with PlanValidator(problem_kind=task.kind, plan_kind=steps.kind) as validator:
        return bool(validator.validate(task, steps))


def solve(
    problem,
    model,
    configuration="optimal",
    state=None,
    costs=UNIT_COSTS,
    seconds=60,
    memory="2G",
    check=True,
):
    """Plan for a problem of plans.py with action model "a" or "b", from its start or a state."""
    option, value = CONFIGURATIONS[configuration]
    value = value.format(seconds=seconds)
    with (
        tempfile.TemporaryDirectory() as folder,
        as_file(files("up_fast_downward").joinpath("downward/fast-downward.py")) as downward,
    ):
        folder = Path(folder)
        task, plan = folder / "problem.pddl", folder / "plan"
        task.write_text(write_problem(problem, model, state, costs), encoding="utf-8")
        command = [sys.executable, str(downward), "--plan-file", str(plan)]
        if CAN_LIMIT:
            command += ["--overall-time-limit", f"{seconds}s", "--overall-memory-limit", memory]
        if option == "--alias":
            command += [option, value]
        command += [str(DOMAIN[model]), str(task)]
        if option == "--search":
            command += [option, value]
        try:
            clock = None if CAN_LIMIT else seconds + 30
            done = subprocess.run(
                command, capture_output=True, text=True, cwd=folder, timeout=clock
            )
        except subprocess.TimeoutExpired:
            return Answer("time")
        text = done.stdout
        answer = Answer(OUTCOMES.get(done.returncode, f"error {done.returncode}"))
        if "Completely explored state space" in text:
            answer.outcome = "unsolvable"
        expanded, memory_kb = (
            _number(p, text) for p in (r"Expanded (\d+) state", r"Peak memory: (\d+) KB")
        )
        answer.expanded = None if expanded is None else int(expanded)
        answer.memory_mb = memory_kb / 1024 if memory_kb else None
        times = [
            _number(p, text)
            for p in (r"Done! \[[\d.]+s CPU, ([\d.]+)s wall-clock\]", r"Total time: ([\d.e-]+)s")
        ]
        answer.seconds = sum(t for t in times if t is not None)
        if answer.outcome == "solved":
            answer.plan = read_plan(re.sub(r";.*", "", plan.read_text(encoding="utf-8")), model)
            answer.cost = int(_number(r"Plan cost: (\d+)", text))
            answer.valid = validate(DOMAIN[model], task, plan) if check else None
        elif answer.outcome.startswith("error"):
            raise RuntimeError(f"Fast Downward: {text[-800:]}{done.stderr[-800:]}")
        return answer
