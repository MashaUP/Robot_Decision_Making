"""Plans as text: a map, a start and a list of actions, one file for each problem.

The same files can be written by hand or by a planner. The first line of a map is its north
side. As in the notebooks of the course north is the direction of growing x, west of growing y.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config import CELL

WAYS = {"n": (-1, 0), "e": (0, 1), "s": (1, 0), "w": (0, -1)}  # change of row and column
YAW = {"n": 0.0, "w": np.pi / 2, "s": np.pi, "e": -np.pi / 2}
LEFT = {"n": "w", "w": "s", "s": "e", "e": "n"}
RIGHT = {v: k for k, v in LEFT.items()}

PUSH_ACTIONS = ("f", "turn_left_90", "turn_right_90")
WALK_ACTIONS = tuple(WAYS)


@dataclass
class Problem:
    """Map symbols: # wall, . free, S start of the robot, G its goal, B box, T target,
    * box on a target, O target that removes the boxes."""

    grid: list
    plan: list
    facing: str = "n"

    def __post_init__(self):
        width = max(map(len, self.grid))
        self.grid = [row.ljust(width, "#") for row in self.grid]
        self.shape = (len(self.grid), width)
        self.walls = self._cells("#")
        self.boxes = self._cells("B*")
        self.sink = bool(self._cells("O"))
        self.targets = self._cells("O" if self.sink else "T*")
        self.start = self._only("S")
        self.goal = self._only("G") if self._cells("G") else None

    def _cells(self, symbols):
        rows, cols = self.shape
        return [(r, c) for r in range(rows) for c in range(cols) if self.grid[r][c] in symbols]

    def _only(self, symbol):
        cells = self._cells(symbol)
        if len(cells) != 1:
            raise ValueError(f"the map needs exactly one {symbol}, found {len(cells)}")
        return cells[0]

    def free(self, cell):
        r, c = cell
        inside = 0 <= r < self.shape[0] and 0 <= c < self.shape[1]
        return inside and self.grid[r][c] != "#"

    def centre(self, cell):
        """World coordinates of the centre of a cell; the start is in the origin."""
        r, c = cell
        return np.array([(self.start[0] - r) * CELL, (self.start[1] - c) * CELL])

    def cell_of(self, xy):
        """Cell that holds a point of the world."""
        return (
            int(self.start[0] - round(float(xy[0]) / CELL)),
            int(self.start[1] - round(float(xy[1]) / CELL)),
        )


def read_problem(path):
    """A file has the parts `map`, `facing` (only for the robot that turns) and `plan`."""
    parts, part = {"map": [], "facing": [], "plan": []}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if part != "map" or not line.strip():  # in a map # is a wall, elsewhere a comment
            line = line.split("#")[0]
        if not line.strip():
            continue
        if line.strip() in parts:
            part = line.strip()
        elif part is None:
            raise ValueError(f"{path}: text before the first part: {line!r}")
        else:
            parts[part].append(line.strip())
    facing = parts["facing"][0] if parts["facing"] else "n"
    return Problem(parts["map"], " ".join(parts["plan"]).split(), facing)


def step(problem, state, action):
    """What an action should do: (robot, facing, boxes) -> next state. Illegal ones raise."""
    robot, facing, boxes = state
    if action == "turn_left_90":
        return robot, LEFT[facing], boxes
    if action == "turn_right_90":
        return robot, RIGHT[facing], boxes
    way = facing if action == "f" else action
    if way not in WAYS:
        raise ValueError(f"unknown action {action!r}")
    dr, dc = WAYS[way]
    ahead, beyond = (robot[0] + dr, robot[1] + dc), (robot[0] + 2 * dr, robot[1] + 2 * dc)
    if not problem.free(ahead):
        raise ValueError(f"{action}: the robot would hit a wall in {ahead}")
    if ahead in boxes:
        if not problem.free(beyond) or beyond in boxes:
            raise ValueError(f"{action}: the box in {ahead} cannot move to {beyond}")
        boxes = tuple(sorted(beyond if b == ahead else b for b in boxes))
        if problem.sink:
            boxes = tuple(b for b in boxes if b not in problem.targets)
    return ahead, facing, boxes


def initial_state(problem):
    return problem.start, problem.facing, tuple(sorted(problem.boxes))


def expected_states(problem):
    """The states the plan goes through, after checking that every action is legal."""
    states = [initial_state(problem)]
    for i, action in enumerate(problem.plan, 1):
        try:
            states.append(step(problem, states[-1], action))
        except ValueError as e:
            raise ValueError(f"action {i} of the plan: {e}") from None
    return states


def solved(problem, state):
    robot, _, boxes = state
    if problem.goal is not None:
        return robot == problem.goal
    return set(boxes) == (set() if problem.sink else set(problem.targets))


def reachable(grid, start, boxes):
    """Cells where the robot can go without pushing."""
    found, queue = {start}, [start]
    while queue:
        r, c = queue.pop()
        for dr, dc in WAYS.values():
            cell = (r + dr, c + dc)
            inside = 0 <= cell[0] < len(grid) and 0 <= cell[1] < len(grid[0])
            if inside and grid[cell[0]][cell[1]] != "#" and cell not in found and cell not in boxes:
                found.add(cell)
                queue.append(cell)
    return found
