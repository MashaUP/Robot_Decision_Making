"""Path planning on a grid of blocks: A*, uniform-cost search, greedy best-first search.

States are the free cells, actions are n, e, s, w, every action costs 1. The three algorithms
are the same best-first search and differ only in the priority of a node: g is the cost of the
way so far, h is the Manhattan distance to the goal.

    A*             f = g + h
    uniform cost   f = g
    greedy         f = h

The Manhattan distance is admissible: one action changes only one coordinate by one, so at least
|dr| + |dc| actions are needed, walls or not. It is consistent: a step to a neighbour changes h by
exactly +1 or -1, so h(n) <= 1 + h(n'). With a consistent heuristic f never decreases along a way
and the first time A* takes a node out of the queue its cost is the lowest: no node is expanded
twice.
"""

import heapq
from collections import deque
from dataclasses import dataclass, field

from plans import WAYS


@dataclass
class Result:
    plan: list | None  # None if there is no way
    expanded: int = 0
    cells: list = field(default_factory=list)  # the way, start included

    @property
    def cost(self):
        return len(self.plan) if self.plan is not None else None


def manhattan(cell, goal):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


PRIORITY = {
    "astar": lambda g, h: g + h,
    "uniform": lambda g, h: g,
    "greedy": lambda g, h: h,
}


def search(grid, start, goal, algorithm="astar"):
    """Best-first graph search. Ties are broken in favour of the nodes closer to the goal, then
    in favour of the newest."""
    priority = PRIORITY[algorithm]
    rows, cols = len(grid), len(grid[0])
    h = manhattan(start, goal)
    queue, order = [(priority(0, h), h, 0, start)], 0
    best, parent, closed = {start: 0}, {start: None}, set()
    while queue:
        _, _, _, cell = heapq.heappop(queue)
        if cell in closed:
            continue  # an older entry of a cell that was reached at a lower cost later
        if cell == goal:
            plan, cells = [], [cell]
            while parent[cell]:
                cell, action = parent[cell]
                plan.append(action)
                cells.append(cell)
            return Result(plan[::-1], len(closed), cells[::-1])
        closed.add(cell)
        for action, (dr, dc) in WAYS.items():
            after = (cell[0] + dr, cell[1] + dc)
            if not (0 <= after[0] < rows and 0 <= after[1] < cols) or grid[after[0]][after[1]]:
                continue
            g = best[cell] + 1
            if g < best.get(after, float("inf")):
                best[after], parent[after] = g, (cell, action)
                h, order = manhattan(after, goal), order - 1
                heapq.heappush(queue, (priority(g, h), h, order, after))
    return Result(None, len(closed))


def distances(grid, start):
    """Number of steps from a cell to every cell that can be reached (breadth first)."""
    far, queue = {start: 0}, deque([start])
    while queue:
        cell = queue.popleft()
        for dr, dc in WAYS.values():
            after = (cell[0] + dr, cell[1] + dc)
            if not grid[after[0]][after[1]] and after not in far:
                far[after] = far[cell] + 1
                queue.append(after)
    return far
